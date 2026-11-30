# MVST-DSSL: A multi-view spatio-temporal dual self-supervised learning model for traffic prediction

PyTorch research implementation of **MVST-DSSL** for multi-step traffic forecasting. The method models four spatial dependency views and uses two auxiliary self-supervised objectives alongside the forecasting loss.

## Model overview

The four **Multi-View Spatial Attention (MVSA)** branches use different supports:

1. **Geographical:** road-network adjacency plus self-loops.
2. **Semantic:** cosine-similarity Top-K connections computed for each mini-batch (Top-K = 10).
3. **Pivotal-node:** nodes selected from road topology (default ratio = 0.2) form an additional attention support, including self-loops.
4. **Sample-dependent dynamic:** graph affinities constructed separately from each input sequence.

Each branch aggregates its own neighbors before the four feature tensors are concatenated and fused by a learned 1×1 convolution. A bidirectional graph-context layer further incorporates road-network transitions.

**SSPM** trains the model to reconstruct randomly masked historical observations. **PDG-CL** aligns representations at the same sample, time step and sensor under the original and edge-perturbed dynamic graph. The forecasting objective and both auxiliary losses train the shared encoder.

## Conventional benchmark protocol

The six datasets are **PEMS03, PEMS04, PEMS07, PEMS08, METR-LA and PEMS-BAY**. All use 5-minute observations, 12-step input and 12-step prediction, chronological 6:2:2 splitting, training-set Z-score statistics and the MAE/RMSE/MAPE metrics averaged over the 12 forecast steps.

The experiment settings reported in Section 4.3 of the revised manuscript are:

| Setting | Value |
| --- | --- |
| Input / time-of-day / day-of-week / adaptive embedding dimensions | 24 / 24 / 24 / 100 |
| Attention heads / Transformer layers / feed-forward dimension | 4 / 2 / 64 |
| Dropout / SSPM masking ratio / InfoNCE temperature | 0.1 / 0.1 / 0.1 |
| Supervised forecasting loss | Masked mean absolute error (MAE) |
| SSPM reconstruction loss (Sec. 3.5, Eq. 21) | Masked MAE over valid masked historical targets; **not MSE** |
| PDG-CL loss (Sec. 3.6) | InfoNCE (cross-entropy over original/perturbed graph representation pairs) |
| SSPM reconstruction / PDG-CL contrastive loss weights | 0.05 / 0.1 |
| Edge-drop candidate ratios | 0.05, 0.10, 0.15, 0.20, 0.25 (validation selection) |
| Reported sensitivity-study choices | PEMS04: 0.15; PEMS08: 0.10; METR-LA: 0.10 |
| Optimizer / learning rate / weight decay | Adam / 0.001 / 0.0015 |
| LR schedule | MultiStepLR milestones 25, 45, 65 |
| Training batch size | 8 for PEMS07; 16 for the other conventional datasets |
| Epoch budget / early-stopping patience / minimum improvement | 80 / 15 / 0.0001 |
| Reported random seeds | 1, 2, 3; three-run average |

For the **three-term training objective** in Sec. 3.7, the compatible runner must evaluate `masked_mae(ssl_pred, ssl_true)` separately from `CFG.TRAIN.LOSS` (forecast MAE) and add `0.05 * L_recon + 0.1 * L_cl`. In the supplied PeMS configurations, `CFG.NULL_VAL = 0.0` governs invalid target filtering. Declaring these weights in a configuration does **not** by itself verify that the installed BasicTS runner processes the model's auxiliary outputs. The repository's existing `SimpleTimeSeriesForecastingRunner` import must be checked against the adapted three-term runner used for the experiments.

For the dataset-by-dataset paths, additional details and the baseline implementation index, consult **[docs/baseline_configurations.md](docs/baseline_configurations.md)**.

## Repository code and configurations

- [Model architecture](baselines/MVST-DSSL/arch/MVST-DSSL.py) (legacy Python class name: `DSTRformer`).
- Dataset-specific model settings: [PEMS03](baselines/MVST-DSSL/PEMS03.py), [PEMS04](baselines/MVST-DSSL/PEMS04.py), [PEMS07](baselines/MVST-DSSL/PEMS07.py), [PEMS08](baselines/MVST-DSSL/PEMS08.py), [METR-LA](baselines/MVST-DSSL/METR-LA.py), [PEMS-BAY](baselines/MVST-DSSL/PEMS-BAY.py).
- [Training entry point](experiments/train.py), using `--cfg` / `-c` to select a configuration and `--gpus` / `-g` for device selection.
- Preprocessing entry points: [PEMS03](scripts/data_preparation/PEMS03/generate_training_data.py), [PEMS04](scripts/data_preparation/PEMS04/generate_training_data.py), [PEMS07](scripts/data_preparation/PEMS07/generate_training_data.py), [PEMS08](scripts/data_preparation/PEMS08/generate_training_data.py), [METR-LA](scripts/data_preparation/METR-LA/generate_training_data.py), [PEMS-BAY](scripts/data_preparation/PEMS-BAY/generate_training_data.py).

The repository provides reference model configurations for all **six conventional datasets**. The METR-LA and PEMS-BAY configurations were added from the manuscript's common hyperparameter protocol and the existing PeMS model schema; these files are **not archived run manifests**. METR-LA uses graph perturbation ratio 0.10, as supported by the sensitivity study. PEMS-BAY uses 0.10 as an explicitly labeled reference default because the paper does not disclose its dataset-specific selected ratio. Both traffic-speed preprocessing scripts now use a chronological 60/20/20 split and exactly three features (normalized speed, time-of-day, day-of-week). Reprocess any existing speed-dataset files after these changes. The adapted three-loss runner and imported architecture modules still require end-to-end verification.

## Reported forecasting results

**Reported in manuscript Tables 2 and 3**, not newly reproduced by editing the public configuration files:

| Dataset | MAE | RMSE | MAPE (%) |
| --- | ---: | ---: | ---: |
| PEMS03 | 14.51 | 24.13 | 14.25 |
| PEMS04 | 18.13 | 29.67 | 12.33 |
| PEMS07 | 19.88 | 33.06 | 8.18 |
| PEMS08 | 13.31 | 22.93 | 8.74 |
| METR-LA | 3.07 | 6.32 | 8.66 |
| PEMS-BAY | 1.52 | 3.46 | 3.55 |

Tables 2 and 3 compare the same 15 selected baseline methods. Appendix A of the paper includes 23 conventional baselines in total.

## Reproduction note

The distributed PeMS configuration defaults have been aligned with the hyperparameter declarations in the revised manuscript. A successful full reproduction requires the corresponding adapted runner to combine supervised forecast masked MAE, SSPM reconstruction masked MAE and graph-contrastive InfoNCE, applies the specified validation-based checkpoint/early-stopping logic, and executes independent runs with seeds 1, 2 and 3. The present files are **not** archival evidence of the historical runs that produced the published numbers.
