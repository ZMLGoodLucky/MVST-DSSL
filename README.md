# MVST-DSSL: A multi-view spatio-temporal dual self-supervised learning model for traffic prediction

PyTorch research implementation of **MVST-DSSL** for multi-step traffic forecasting. The method models four spatial dependency views and uses two auxiliary self-supervised objectives alongside the forecasting loss.

## Model overview

The four **Multi-View Spatial Attention (MVSA)** branches use different supports:

1. **Geographical:** road-network adjacency plus self-loops.
2. **Semantic:** cosine-similarity Top-K connections computed for each mini-batch (Top-K = 10).
3. **Pivotal-node:** nodes selected from road topology (default ratio = 0.2) form an additional attention support, including self-loops.
4. **Sample-dependent dynamic:** graph affinities constructed separately from each input sequence.

Each branch aggregates its own neighbors before the four feature tensors are concatenated and fused by a learned 1×1 convolution. A bidirectional graph-context layer further incorporates road-network transitions.

**SSPM** randomly masks and reconstructs the traffic-observation channel at selected sensor–time positions, while leaving time-of-day and day-of-week features intact. The time-series embedding is computed from the masked input. **PDG-CL** constructs a symmetric, sample-dependent affinity graph from historical traffic, then feeds the original and edge-perturbed graph supports into the fourth graph-attention branch for contrastive training. Paired graph edges are removed symmetrically while self-loops are retained. Positive pairs refer to the same sample, time step and sensor. The forecasting objective and both auxiliary losses train the shared encoder.

## Conventional benchmark protocol

The six datasets are **PEMS03, PEMS04, PEMS07, PEMS08, METR-LA and PEMS-BAY**. All use 5-minute observations, 12-step input and 12-step prediction, chronological 6:2:2 splitting, training-set Z-score statistics and the MAE/RMSE/MAPE metrics averaged over the 12 forecast steps.

Model and training settings:

| Setting | Value |
| --- | --- |
| Input / time-of-day / day-of-week / adaptive embedding dimensions | 24 / 24 / 24 / 100 |
| Attention heads / Transformer layers / feed-forward dimension | 4 / 2 / 64 |
| Dropout / SSPM masking ratio / InfoNCE temperature | 0.1 / 0.1 / 0.1 |
| Supervised forecasting loss | Masked mean absolute error (MAE) |
| SSPM reconstruction loss (Sec. 3.5, Eq. 21) | Masked MAE over valid masked historical traffic values |
| PDG-CL loss (Sec. 3.6) | InfoNCE (cross-entropy over original/perturbed graph representation pairs) |
| SSPM reconstruction / PDG-CL contrastive loss weights | 0.05 / 0.1 |
| Edge-drop candidate ratios | 0.05, 0.10, 0.15, 0.20, 0.25 (validation selection) |
| Graph perturbation ratios (PEMS04 / PEMS08 / METR-LA) | PEMS04: 0.15; PEMS08: 0.10; METR-LA: 0.10 |
| Optimizer / learning rate / weight decay | Adam / 0.001 / 0.0015 |
| LR schedule | MultiStepLR milestones 25, 45, 65 |
| Training batch size | 8 for PEMS07; 16 for the other conventional datasets |
| Epoch budget / early-stopping patience / minimum improvement | 80 / 15 / 0.0001 |
| Random seeds | 1, 2, 3; three-run average |

The training objective is `L_total = L_pred + 0.05 * L_recon + 0.10 * L_cl`. Forecasting and masked reconstruction use separate masked-MAE terms; graph-structural contrastive learning uses InfoNCE. The training runner combines all three loss components.

For the dataset-by-dataset paths, additional details and the baseline implementation index, consult **[docs/baseline_configurations.md](docs/baseline_configurations.md)**.

## Repository code and configurations

- [Model architecture](baselines/MVST-DSSL/arch/MVST-DSSL.py) (Python class: `DSTRformer`).
- Dataset-specific model settings: [PEMS03](baselines/MVST-DSSL/PEMS03.py), [PEMS04](baselines/MVST-DSSL/PEMS04.py), [PEMS07](baselines/MVST-DSSL/PEMS07.py), [PEMS08](baselines/MVST-DSSL/PEMS08.py), [METR-LA](baselines/MVST-DSSL/METR-LA.py), [PEMS-BAY](baselines/MVST-DSSL/PEMS-BAY.py).
- [Training entry point](experiments/train.py), using `--cfg` / `-c` to select a configuration and `--gpus` / `-g` for device selection.
- Preprocessing entry points: [PEMS03](scripts/data_preparation/PEMS03/generate_training_data.py), [PEMS04](scripts/data_preparation/PEMS04/generate_training_data.py), [PEMS07](scripts/data_preparation/PEMS07/generate_training_data.py), [PEMS08](scripts/data_preparation/PEMS08/generate_training_data.py), [METR-LA](scripts/data_preparation/METR-LA/generate_training_data.py), [PEMS-BAY](scripts/data_preparation/PEMS-BAY/generate_training_data.py).

Model configurations cover all **six conventional datasets**. METR-LA uses 207 sensors and graph perturbation ratio 0.10. PEMS-BAY uses 325 sensors and a configurable graph perturbation ratio initialized at 0.10. The speed-dataset preprocessing scripts use chronological 60/20/20 splits and three input channels (normalized speed, time-of-day and day-of-week).

## Reported forecasting results

**Twelve-step mean forecasting results (Tables 2 and 3):**

| Dataset | MAE | RMSE | MAPE (%) |
| --- | ---: | ---: | ---: |
| PEMS03 | 14.51 | 24.13 | 14.25 |
| PEMS04 | 18.13 | 29.67 | 12.33 |
| PEMS07 | 19.88 | 33.06 | 8.18 |
| PEMS08 | 13.31 | 22.93 | 8.74 |
| METR-LA | 3.07 | 6.32 | 8.66 |
| PEMS-BAY | 1.52 | 3.46 | 3.55 |

Tables 2 and 3 compare the same 15 selected baseline methods. Appendix A of the paper includes 23 conventional baselines in total.

## Training and evaluation

Train and validation settings include 80 epochs, validation-MAE checkpoint selection, and three random seeds (1, 2, 3). The dataset-specific configuration and data preparation scripts are linked above.
