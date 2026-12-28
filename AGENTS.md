# Email outreach research

## Paper and research scope

- [Our manuscript](paper/ivanotym.tex) studies cold-start recipient selection for a new email template. Each row of the interaction matrix is a template and each column is a recipient. The model learns from historical opens, then uses opens observed during a campaign to select the next batch without retraining the autoencoder.
- [Žid et al., CIKM 2025](literature/sae-mab-ts.pdf) provide the baseline. A shallow autoencoder (SAE) with diagonal correction models recipient-to-recipient influence. The bandit score is `s = alpha * phi * p + (1 - alpha) * f`, where `phi` is historical open rate, `p` is outgoing influence and `f` is confidence given current opens. Each eligible recipient is an arm. Batch selection draws from `Beta(G*s, G*(1-s))`.
- [Cha and Thiyagalingam, ICML 2023](literature/dae.pdf) motivate deterministic Euler encoding as an architectural bias for disentanglement. Our model encodes `m → 2d → d`, min-max scales each template's own latent vector, applies learnable per-factor stretch and offset, and decodes each factor's cosine/sine pair through a linear layer and sigmoid. Training uses reconstruction BCE with configurable positive-class weight. The deep model estimates `p` from one-hot reconstructions and uses a joint reconstruction of observed opens for `f`.
- The paper uses XCampaign (131,918 recipients, 160 templates), chronological validation/test splits of 5/10 templates, and simulated open delays. Compare Recall-AUC over the full sending-fraction curve and Recall at 5, 15, 25, 35, 50 and 75%. The draft reports baseline/deep Recall-AUC of 0.8914/0.9068 over 100 simulations. Attribution to Euler encoding requires a matched deep ablation. The draft also calls for supervised disentanglement metrics on synthetic data with known factors and latent traversals on real campaigns.

## File map

```text
paper/
  ivanotym.tex, ivanotym.bib, architecture.pdf  # manuscript, references, model figure
  acmart.cls, ACM-Reference-Format.bst          # ACM LaTeX support
literature/
  sae-mab-ts.pdf, dae.pdf                      # baseline and disentanglement papers
pyproject.toml, Makefile, requirements.txt      # package, CLI entry points, dev tools, pins
src/email_outreach/
  sae_based_mab/
    sae.py                                    # shallow and deep autoencoders, Euler layers
    sae_based_mab.py                           # scoring, Thompson Sampling, simulation
    dataset.py                                # splits, matrices, delays, training datasets
    abstract_mab.py                            # grid search and rolling test orchestration
    config.py, metrics.py                     # config, result records, recall and AUC
    coef_scheduler.py, template_weight.py     # score schedules and historical weights
  experiment_utils/
    run_grid_search.py, test_any_model.py      # CLI entry points
    experiment_constants.py, metric_loader.py # result paths and readers
  utils/
    constants.py, data_loader_utils.py, common_utils.py  # package root, Parquet, seeds
  interpretability/experiment.ipynb            # latent traversals and decoder analysis
  notes/
    experiment_summary.py                     # aggregate recall/precision/AUC and plot
    exp/dd_auto.ipynb, experiment_summary_template.ipynb
  data/subsets/                               # local input Parquet, gitignored
  experiments/                                # local configs and results, gitignored
  interpretability/data/                       # local model and split dumps, gitignored
```

## Core code

- `AutoencoderDataset.from_disk_data_split()` cleans mailshots, sorts their IDs, and makes chronological splits with a shared training-recipient index. The experiment runners keep recipients with at least one training open. `PositiveAutoencoderDataset` supplies open vectors as targets and can mask inputs for denoising. `select_opened_indices()` exposes feedback as simulated time advances.
- `ShallowAutoencoder` uses learned `E` and `D` with LayerNorm and diagonal subtraction. `ShallowDisentanglingAutoencoder` uses bias-free linear layers, and `DeepDisentanglingAutoencoder` uses a two-layer encoder. Both disentangling models apply `LayerStretch` before Euler encoding and dropout after it. `LayerStretch` initializes the stretch to π and the offset to zero. They inherit fitting and inference from `AbstractDisentanglingAutoencoder`. For traversals, `latent()` returns angles in radians before Euler encoding and `reconstruction()` returns logits.
- `ContextualBanditWithAutoencoder.fit()` trains offline. `predict()` simulates sends and feedback, then scores the remaining recipients. The default `T=2880`, `num_splits=24`, `sent_by_T=0.15` give a 48-hour horizon and 24 active batches. `p_score` computes one-hot reconstructions in chunks and caches their summaries. `calculate_auc()` and `calculate_recall_precision_at_quantiles()` rank by `prediction - stage` within each mailshot and weight curves by eligible recipient count.
- Use `autoencoder_type="shallow", naive_f=true` for the baseline and `autoencoder_type="deep_disentangling", naive_f=false` for the paper's deep scoring path. Use `autoencoder_type="shallow_disentangling"` for the shallow Euler model. Use mean `p`, constant alpha, uniform template weights and the original score (`revised_s=false`). Double SAE with negative feedback, alternative influence statistics, score schedules and recency weights are exploratory variants. Verify the code revision behind saved ablation runs such as `exp_no_euler_2`.

## Run experiments

Use Python 3.12+ and `python -m pip install -e .` from the repo root so the CLI finds the data and artifacts in `src/email_outreach/`. Place the sender's file at `src/email_outreach/data/subsets/sender_mails_1.parquet` for sender 1, with columns `mailshot_id`, `user_id`, `opened` and `time_to_open`. Use a fresh version per experiment.

1. **Grid search.** Create `src/email_outreach/experiments/1/contextual_bandit/deep-demo/grid_search_config.json`. Every entry in `param_grid` is a list of candidate values for a field in `ContextualBanditWithAutoencoderConfig`. Omitted fields use dataclass defaults. This minimal deep grid is a workflow example.

   ```json
   {"param_grid": {"autoencoder_type": ["deep_disentangling"], "naive_f": [false], "d": [12, 20]}, "random_state": 42}
   ```

2. **Select by validation Recall-AUC, then test the winner.**

   ```bash
   grid-search --sender_id 1 --model contextual_bandit --version deep-demo --split_sizes 5 10 --n_jobs 1
   test-any-model --sender_id 1 --model contextual_bandit --experiment_version deep-demo --split_sizes 10 --repetitions 10 --n_jobs 1
   ```

   Grid search exhausts the Cartesian product by default. Pass `--n_samples N` to sample combinations. Pass split sizes and parallelism on the command line. The grid writes `all_results.csv`, `grid_search_summary.json`, and per-trial summaries under the version directory. It saves the winning config to `experiments/test_set/1/contextual_bandit/deep-demo/config.json` relative to the package root. Both CLIs use the same bandit class.

   Testing refits for each of the last 10 templates per repetition using the templates before it as training data. Ten repetitions give 100 simulations. Each writes `results.csv.gz` and `config.json` under `exp_<fold>_<repetition>/` beside the winning config. Point `notes/experiment_summary_template.ipynb` at that version to generate tables and curves.

3. **Optional interpretability checkpoints.** Add `--save_interpretability` to `test-any-model` or pass `save_interpretability=True` to `ContextualBanditWithAutoencoder.test()`. Each worker writes to its own `exp_<fold>_<repetition>/interpretability/` folder. The first campaign of the first repetition is `exp_1_0`. Each folder contains the full fitted `autoencoder.pt`, its constructor arguments in `autoencoder_args.json`, and the exact split arguments including the simulation seed in `dataset_args.json`. Double SAE also saves `negative_autoencoder.pt`.

   To reload a trusted checkpoint, set `artifact_dir` to that folder and use the same sender Parquet file.

   ```python
   import json
   import torch
   from email_outreach.sae_based_mab.dataset import AutoencoderDataset

   dataset_args = json.loads((artifact_dir / "dataset_args.json").read_text())
   train, test, _ = AutoencoderDataset.from_disk_data_split(**dataset_args)
   autoencoder = torch.load(artifact_dir / "autoencoder.pt", weights_only=False).eval()
   ```

## Reproducibility caveats

- For old configs such as `true_baseline`, check keys against the current dataclass. Constant alpha now lives in `alpha_params`.
- The test runner currently passes the evaluated template to `fit()` as validation, so it can influence early stopping. Grid prediction also reuses `sent_at_stage` across validation templates. Check these behaviors before treating new runs as clean held-out comparisons.
- The loader simulates exponential delays with the observed delay in minutes as the scale. In mean `p` scoring, the code zeroes self influence and still divides by the full recipient count. Read the implementation and saved configs when reconciling results with the manuscript's equations.
