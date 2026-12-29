"""Campaign-level diagnostics for the rolling XCampaign experiments."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

from email_outreach.interpretability.campaign import (
    GRID,
    encode_opens,
    factor_responses,
)
from email_outreach.sae_based_mab.dataset import _clean_mails, _simulate_time_to_open
from email_outreach.sae_based_mab.sae import EulerEncoding
from email_outreach.utils.data_loader_utils import load_data_for_sender


def histories():
    """Build the deterministic part of each split once for all ten seeds.

    The cleaned table has one row per send. Keep the loader's sorted index
    of training openers and original test row order for the delay draws.
    """
    mails = _clean_mails(load_data_for_sender(1))
    users, ids = pd.factorize(mails.user_id, sort=True)
    templates = mails.mailshot_id.to_numpy()
    opened = mails.opened.to_numpy(dtype=bool)
    n = templates.max() + 1
    matrix = np.zeros((n, len(ids)), dtype=np.float32)
    matrix[templates[opened], users[opened]] = 1
    sends = np.zeros_like(matrix, dtype=bool)
    sends[templates, users] = True
    tests = mails.loc[templates >= n - 10].copy()
    del mails, users, templates, opened

    for mid in range(n - 10, n):
        counts = matrix[:mid].sum(axis=0, dtype=float)
        keep = counts > 0
        rates = counts[keep] / sends[:mid].sum(axis=0)[keep]
        test = tests[tests.mailshot_id == mid].copy()
        test.user_id = ids[keep].get_indexer(test.user_id)
        test = test[test.user_id >= 0]
        yield matrix[:mid, keep], rates, test


def first_update(folder, test, results, fold):
    """Match the two seed draws in AutoencoderDataset.from_disk_data_split."""
    split = json.loads((folder / "interpretability/dataset_args.json").read_text())
    config = json.loads((folder / "config.json").read_text())
    assert split["sender_id"] == 1 and split["remove_users_below_n_opens"] == 1
    assert split["split_sizes"] == [1, 10 - fold]
    (mid,) = test.mailshot_id.unique()
    rng = np.random.default_rng(split["seed"])
    rng.integers(0, 2**32 - 1)  # training seed
    test_seed = int(rng.integers(0, 2**32 - 1))
    delays = _simulate_time_to_open(test, test_seed)[mid]
    sent = np.flatnonzero(results.stage == 0)
    assert results.present_in_prediction.iloc[sent].all()
    minutes = config["T"] // config["num_splits"]
    assert minutes == 120
    seen = sent[delays.loc[sent].to_numpy() <= minutes]
    inputs = torch.zeros(12, len(results))
    inputs[1, seen] = 1
    for row in inputs[2:]:
        row[rng.choice(sent, len(seen), replace=False)] = 1
    return inputs, len(sent)


@torch.inference_mode()
def feedback(model, inputs, size, results):
    """Compare zero, observed and ten randomized encodings on identical candidates."""
    eligible = results.present_in_prediction.to_numpy()
    remaining = np.flatnonzero(eligible & (results.stage.to_numpy() > 0))
    labels = results.opened.to_numpy()
    angles = model.latent(inputs)
    features = model.euler(angles)
    logits = model.decoder(features)
    scores = logits.numpy()[:, remaining]
    top = remaining[np.argpartition(-scores, size - 1, axis=1)[:, :size]]
    precision = labels[top].mean(axis=1)
    enter = np.setdiff1d(top[1], top[0])
    leave = np.setdiff1d(top[0], top[1])
    assert len(enter) == len(leave) > 0

    weights = model.decoder.weight[enter]
    delta = (weights * (features[1] - features[0])).reshape(len(enter), -1, 2).sum(-1)
    torch.testing.assert_close(
        delta.sum(1), logits[1, enter] - logits[0, enter], atol=1e-5, rtol=1e-5
    )
    strongest = delta.abs().topk(3, dim=1)
    share = strongest.values.sum(1) / delta.abs().sum(1)
    detail = pd.DataFrame(
        {
            "start_deg": angles[0].rad2deg(),
            "end_deg": angles[1].rad2deg(),
            "mean_change": delta.mean(0),
            "mean_absolute": delta.abs().mean(0),
            "among_top_three": torch.bincount(
                strongest.indices.flatten(), minlength=angles.shape[1]
            )
            / len(enter),
        }
    )
    return (
        dict(
            observed_opens=int(inputs[1].sum()),
            batch=size,
            promoted=len(enter),
            before=precision[0],
            after=precision[1],
            shuffle=precision[2:].mean(),
            turnover=len(enter) / size,
            enter=labels[enter].mean(),
            exit=labels[leave].mean(),
            top3=share.mean().item(),
        ),
        detail,
    )


def structure(model, history):
    """Summarize within-fit measures without assuming a shared order of factors."""
    coordinates, _ = encode_opens(model, history)
    _, ends, swings, _ = factor_responses(model, coordinates.numpy())
    spans = np.degrees(abs(ends[:, 1] - ends[:, 0]))
    corr = pd.DataFrame(coordinates.numpy()).corr(method="spearman").to_numpy()
    rho = np.abs(corr[np.triu_indices(len(corr), 1)])
    k = round(0.01 * len(swings))
    groups = []
    for swing in swings.T:
        indices = np.argsort(-swing, kind="stable")[:k]
        if swing[indices[-1]] > 1e-5:
            groups.append(set(indices))
    overlap = [len(a & b) / k for a, b in combinations(groups, 2)]
    return dict(
        span_min=spans.min(),
        span_med=np.median(spans),
        span_max=spans.max(),
        pairs=int(np.isfinite(rho).sum()),
        groups=len(groups),
        rho_med=np.nanmedian(rho),
        rho_max=np.nanmax(rho),
        overlap_med=np.median(overlap),
        overlap_max=max(overlap),
    )


def neighborhoods(model, rates, results):
    """Use the original 36 weights and the same standardization as decoder_projection."""
    mask = results.present_in_prediction.to_numpy()
    weights = model.decoder.weight.detach().numpy()[mask]
    opened = results.opened.to_numpy()[mask]
    deciles = pd.qcut(rates[mask], 10, labels=False, duplicates="drop")
    rows = []
    for decile in np.unique(deciles):
        idx = np.flatnonzero(deciles == decile)
        labels = opened[idx]
        nn = NearestNeighbors(n_neighbors=20, algorithm="brute").fit(weights[idx])
        # Without a query matrix, sklearn removes the query recipient.
        neighbors = nn.kneighbors(return_distance=False)
        share = labels[neighbors].mean(axis=1)
        rows.append([len(idx), share[labels].mean(), share[~labels].mean()])
    rows = np.array(rows)
    assert np.isfinite(rows).all()
    a, b = np.average(rows[:, 1:], axis=0, weights=rows[:, 0])
    return dict(neighbor_open=a, neighbor_closed=b, neighbor_gap=a - b)


def batch_recall(results):
    """Cumulative recall at complete batch boundaries, before the final draw."""
    eligible = results[results.present_in_prediction]
    counts = np.bincount(eligible.stage, weights=eligible.opened, minlength=25)
    return counts[:24].cumsum() / counts.sum()


def summarize():
    """Read trusted local checkpoints. Only the Euler model needs saved weights."""
    rows, curves = [], []
    for fold, (history, rates, test) in enumerate(histories(), 1):
        for rep in range(10):
            run = f"exp_{fold}_{rep}"
            folder = GRID / run
            results = pd.read_csv(folder / "results.csv.gz")
            linear = pd.read_csv(
                GRID.parent / "ablation_lin_euler" / run / "results.csv.gz"
            )
            cols = ["present_in_prediction", "opened"]
            pd.testing.assert_frame_equal(results[cols], linear[cols])
            np.testing.assert_array_equal(
                np.flatnonzero(results.present_in_prediction), np.sort(test.user_id)
            )
            np.testing.assert_array_equal(
                results.opened.iloc[test.user_id], test.opened
            )
            np.testing.assert_array_equal(
                np.bincount(results.stage), np.bincount(linear.stage)
            )
            for method, frame in [("Euler", results), ("Linearized", linear)]:
                curves.append(
                    dict(
                        fold=fold,
                        rep=rep,
                        method=method,
                        **{f"b{i}": r for i, r in enumerate(batch_recall(frame), 1)},
                    )
                )

            model = torch.load(
                folder / "interpretability/autoencoder.pt",
                map_location="cpu",
                weights_only=False,
            ).eval()
            assert isinstance(model.euler, EulerEncoding)
            assert model.encoder.weight.shape == (18, history.shape[1])
            inputs, size = first_update(folder, test, results, fold)
            stats, detail = feedback(model, inputs, size, results)
            if fold == 1 and rep == 0:
                illustration = detail
            rows.append(
                dict(
                    fold=fold,
                    rep=rep,
                    **stats,
                    **structure(model, history),
                    **neighborhoods(model, rates, results),
                )
            )
        print(f"Campaign {fold} complete", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(curves), illustration
