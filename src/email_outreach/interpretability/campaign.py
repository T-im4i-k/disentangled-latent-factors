"""Reconstruct the shallow Euler case study from a rolling test run."""

import json

import numpy as np
import pandas as pd
import torch

from email_outreach.experiment_utils.experiment_constants import get_test_folder_path
from email_outreach.sae_based_mab.dataset import AutoencoderDataset
from email_outreach.sae_based_mab.sae import EulerEncoding
from email_outreach.utils.constants import ROOT_FOLDER

PAPER = ROOT_FOLDER.parents[1] / "paper"
GRID = get_test_folder_path(1, "contextual_bandit", "shallow_disentangling_grid")


def load_run(run="exp_1_0"):
    """Load a trusted local checkpoint and check recipient alignment before analysis."""
    folder = GRID / run
    artifacts = folder / "interpretability"
    args = json.loads((artifacts / "autoencoder_args.json").read_text())
    split = json.loads((artifacts / "dataset_args.json").read_text())
    config = json.loads((folder / "config.json").read_text())
    model = torch.load(
        artifacts / "autoencoder.pt", map_location="cpu", weights_only=False
    ).eval()
    train, test, later = AutoencoderDataset.from_disk_data_split(**split)
    results = pd.read_csv(folder / "results.csv.gz")
    n, d = args["n"], args["d"]
    assert isinstance(model.euler, EulerEncoding)
    assert model.encoder.weight.shape == (d, n) and model.decoder.weight.shape == (
        n,
        2 * d,
    )
    assert (
        config["d"] == d and config["dropout"] == args["dropout_p"] == model.dropout.p
    )
    assert len(test) == 1 and train.num_users == n == len(results)
    np.testing.assert_array_equal(results.opened, test.opens[0])
    np.testing.assert_array_equal(results.present_in_prediction, test.sends[0])
    print(
        f"{GRID.name}/{run} · {d} factors · {n:,} recipients · {len(train)} training templates"
    )
    print(
        f"Test template {test.mailshot_ids[0]} · {results.present_in_prediction.sum():,} eligible · seed {split['seed']}"
    )
    return model, train, test, later, results, config


@torch.inference_mode()
def encode_opens(model, opens):
    """Return within-template normalized coordinates and their angles in radians."""
    inputs = torch.tensor(opens)
    raw = model.encoder(inputs)
    low = raw.amin(dim=-1, keepdim=True)
    high = raw.amax(dim=-1, keepdim=True)
    normalized = (raw - low) / (high - low + model.norm.eps)
    angles = model.latent(inputs)
    torch.testing.assert_close(
        normalized * model.norm.gamma * model.norm.alpha + model.norm.beta, angles
    )
    return normalized, angles


def factor_responses(model, normalized, steps=101):
    """Sweep one factor at a time between its training 5th and 95th percentiles.

    Additivity lets us compute logit swings without choosing a campaign anchor.
    The two endpoints follow increasing normalized activation, even for negative stretches.
    """
    windows = np.quantile(normalized, [0.05, 0.95], axis=0).T
    gamma = model.norm.gamma.detach().numpy() * model.norm.alpha
    beta = model.norm.beta.detach().numpy()
    endpoints = beta[:, None] + gamma[:, None] * windows
    weights = model.decoder.weight.detach().numpy()
    swings = np.empty((len(weights), len(gamma)))
    changes = np.empty_like(swings)
    for k, (start, end) in enumerate(endpoints):
        theta = np.linspace(start, end, steps)
        values = weights[:, 2 * k : 2 * k + 2] @ np.stack(
            [np.cos(theta), np.sin(theta)]
        )
        swings[:, k] = np.ptp(values, axis=1)
        changes[:, k] = values[:, -1] - values[:, 0]
    return windows, endpoints, swings, changes
