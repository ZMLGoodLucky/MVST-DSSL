# Conventional Traffic Benchmark Configurations

This document summarizes the six conventional traffic forecasting benchmarks, data preparation, model configurations, reference implementations and results.

## Baseline configuration and fairness principles

The controlled reproduction protocol distinguishes shared experimental settings from model-specific hyperparameters:

- **Shared evaluation settings:** use 12 historical steps to predict 12 future steps, a chronological 60/20/20 train/validation/test split, training-only Z-score statistics, inverse scaling, and the same MAE, RMSE and MAPE evaluation across all six conventional datasets.
- **Shared neural training settings:** for controlled reproduction, use Adam, early stopping with patience 15 (minimum improvement 0.0001), validation MAE for checkpoint selection, and a training batch size of 8 for PEMS07 and 16 for the other datasets. Use seeds 1, 2 and 3. These gradient-based settings do not apply to HA, ARIMA or VAR.
- **Model-specific settings:** prioritize the original authors' released dataset-specific configurations for learning rate, hidden/embedding dimensions, network depth, dropout and other architectural parameters. Where a corresponding setting is unavailable, use a validation-selected starting point close to MVST-DSSL (e.g., learning rate 0.001 and hidden dimension 64 where architecturally appropriate). Retain the model's essential mechanisms and objectives rather than forcing identical architectures. Use the upstream training budget and compatible learning-rate schedules where specified; otherwise start with 80 epochs and MultiStepLR milestones [25, 45, 65]. Tune using the validation split only.

The upstream reference values in Section 4.2 are provided separately from the shared settings above; original batch sizes, optimizers and stopping criteria are retained in that table for reference, not as overrides of the controlled reproduction protocol.

## 1. Conventional datasets and evaluation protocol

| Dataset | Nodes | Edges | Time steps | Period | Resolution | Target |
| --- | ---: | ---: | ---: | --- | --- | --- |
| PEMS03 | 358 | 547 | 26,208 | Sep–Nov 2018 | 5 min | Flow |
| PEMS04 | 307 | 340 | 16,992 | Jan–Feb 2018 | 5 min | Flow |
| PEMS07 | 883 | 866 | 28,224 | May–Aug 2017 | 5 min | Flow |
| PEMS08 | 170 | 295 | 17,856 | Jul–Aug 2016 | 5 min | Flow |
| METR-LA | 207 | 1,515 | 34,272 | Mar–Jun 2012 | 5 min | Speed |
| PEMS-BAY | 325 | 2,369 | 52,116 | Jan–Jun 2017 | 5 min | Speed |

- Chronological train/validation/test split: **60% / 20% / 20%**.
- Input / prediction: **12 / 12 steps**, i.e. 60 minutes of history and 60 minutes forecast.
- Z-score statistics are fitted on the **training split only**; predictions are inverse-scaled for reporting.
- Metrics are 12-step average **MAE, RMSE and MAPE**; MAPE excludes zero-valued ground-truth targets.

## 2. MVST-DSSL hyperparameters

| Item | Specification |
| --- | --- |
| Framework / conventional-benchmark hardware | PyTorch; single NVIDIA GeForce RTX 4090 |
| Input / time-of-day / day-of-week / adaptive embedding dims | 24 / 24 / 24 / 100 |
| Attention heads / Transformer layers / FFN dimension | **4 / 2 / 64** |
| Dropout / SSPM input mask ratio / InfoNCE temperature | **0.1 / 0.1 / 0.1** |
| Semantic Top-K / pivotal node ratio (Sec. 3.3) | 10 / 0.2 |
| Graph perturbation candidates | {0.05, 0.10, 0.15, 0.20, 0.25}; chosen using validation |
| Selected perturbation in sensitivity study (Sec. 4.8) | PEMS04 0.15; PEMS08 0.10; METR-LA 0.10 |
| Supervised prediction loss (Sec. 3.7) | Masked mean absolute error (MAE) |
| SSPM reconstruction loss (Sec. 3.5, Eq. 21) | **Masked MAE** over valid masked traffic-observation values |
| PDG-CL contrastive loss (Sec. 3.6) | InfoNCE (cross-entropy) |
| Reconstruction / contrastive loss weights | 0.05 / 0.10 |
| Optimizer / initial learning rate / weight decay | Adam / 0.001 / 0.0015 |
| LR schedule | MultiStepLR: milestones [25, 45, 65] |
| Batch size | PEMS07: 8; remaining conventional datasets: 16 |
| Max epochs / early-stopping patience / minimum improvement | 80 / 15 / 0.0001 |
| Validation selection | Lowest validation MAE |
| Reported runs | Three seeds: 1, 2, 3; arithmetic mean of three results |

The joint objective is `L_total = L_pred + 0.05 * L_recon + 0.10 * L_cl`. Forecasting and SSPM reconstruction use masked MAE, while PDG-CL uses InfoNCE. SSPM masks only traffic observations at selected sensor–time locations; TOD and DOW inputs are kept unchanged. The time-series embedding is constructed from the masked traffic sequence. The fourth attention branch uses the symmetric dynamic affinity graph formed from observed traffic averages and learned node embeddings; the contrastive view drops symmetric edge pairs while preserving self-loops. The model returns `(forecast, (ssl_pred, ssl_true), cl_loss)` and the training runner combines the three terms.

The hidden-dimension sensitivity experiment in Sec. 4.8 tests {16, 32, 64, 128, 256} on PEMS04, PEMS08 and METR-LA and selects 64 for the displayed comparison. Other internal embedding and decoder dimensions are not interchangeable with the Transformer FFN width.

## 3. Conventional model configuration and data preparation paths

| Dataset | MVST-DSSL config | FFN / layers / input mask / train batch | Graph edge-drop setting |
| --- | --- | --- | --- |
| PEMS03 | [PEMS03.py](../baselines/MVST-DSSL/PEMS03.py) | 64 / 2 / 0.10 / 16 | 0.10 (configuration) |
| PEMS04 | [PEMS04.py](../baselines/MVST-DSSL/PEMS04.py) | 64 / 2 / 0.10 / 16 | 0.15 |
| PEMS07 | [PEMS07.py](../baselines/MVST-DSSL/PEMS07.py) | 64 / 2 / 0.10 / 8 | 0.10 (configuration) |
| PEMS08 | [PEMS08.py](../baselines/MVST-DSSL/PEMS08.py) | 64 / 2 / 0.10 / 16 | 0.10 |
| METR-LA | [METR-LA.py](../baselines/MVST-DSSL/METR-LA.py) | 64 / 2 / 0.10 / 16 | 0.10 (sensitivity study) |
| PEMS-BAY | [PEMS-BAY.py](../baselines/MVST-DSSL/PEMS-BAY.py) | 64 / 2 / 0.10 / 16 | 0.10 (configuration) |

Architecture source: [MVST-DSSL.py](../baselines/MVST-DSSL/arch/MVST-DSSL.py). The architecture class is `DSTRformer`. Training entry point: [experiments/train.py](../experiments/train.py), flags `--cfg` / `-c` and `--gpus` / `-g`.

Data preparation: [PEMS03](../scripts/data_preparation/PEMS03/generate_training_data.py), [PEMS04](../scripts/data_preparation/PEMS04/generate_training_data.py), [PEMS07](../scripts/data_preparation/PEMS07/generate_training_data.py), [PEMS08](../scripts/data_preparation/PEMS08/generate_training_data.py), [METR-LA](../scripts/data_preparation/METR-LA/generate_training_data.py), [PEMS-BAY](../scripts/data_preparation/PEMS-BAY/generate_training_data.py).

The speed-dataset preprocessing scripts for [METR-LA](../scripts/data_preparation/METR-LA/generate_training_data.py) and [PEMS-BAY](../scripts/data_preparation/PEMS-BAY/generate_training_data.py) use 60/20/20 chronological splits, training-set Z-score normalization and three input channels: speed, time-of-day and day-of-week.

Dataset configurations specify model parameters, optimization settings, and data loaders. For three-run evaluation, use `CFG.ENV.SEED` values 1, 2 and 3.

## 4. Baseline reference implementations

The following links provide implementation references and configuration examples for the conventional comparison models.

| Model | Upstream reference / configuration entry |
| --- | --- |
| HA | [DCRNN paper, Appendix E](https://arxiv.org/abs/1707.01926): seasonal historical average |
| ARIMA | [DCRNN paper, Appendix E](https://arxiv.org/abs/1707.01926): ARIMA reference |
| VAR | [DCRNN paper, Appendix E](https://arxiv.org/abs/1707.01926): VAR reference |
| DCRNN | [METR-LA YAML](https://github.com/liyaguang/DCRNN/blob/master/data/model/dcrnn_la.yaml), [PEMS-BAY YAML](https://github.com/liyaguang/DCRNN/blob/master/data/model/dcrnn_bay.yaml) |
| STGCN | [upstream main.py](https://github.com/VeritasYin/STGCN_IJCAI-18/blob/master/main.py) |
| ASTGCN | [PEMS04/08 configurations](https://github.com/wanhuaiyu/ASTGCN/tree/master/configurations) |
| GWNet | [upstream training arguments](https://github.com/nnzhan/Graph-WaveNet/blob/master/train.py) |
| STSGCN | [archived dataset configuration directories](https://github.com/Davidham3/STSGCN/tree/master/archive/mxnet/config) |
| STFGNN | [dataset configuration directories](https://github.com/MengzhangLI/STFGNN/tree/master/config) |
| STGODE | [upstream implementation](https://github.com/square-coder/STGODE) |
| STG-NCDE | [PEMSD4 configuration](https://github.com/jeongwhanchoi/STG-NCDE/blob/main/model/PEMSD4_GCDE.conf) |
| DSTAGNN | [PEMS03/04/07/08 configuration files](https://github.com/SYLan2019/DSTAGNN/tree/main/configurations) |
| STAEformer | [dataset YAML](https://github.com/XDZhelheim/STAEformer/blob/main/model/STAEformer.yaml) |
| GRAM-ODE | [upstream implementation](https://github.com/zbliu98/GRAM-ODE) |
| PDFormer | [PEMS08 dataset settings](https://github.com/BUAABIGSCity/PDFormer/blob/master/PeMS08.json), [model defaults](https://github.com/BUAABIGSCity/PDFormer/blob/master/libcity/config/model/traffic_state_pred/PDFormer.json) |
| Auto-DSTSGN | [architecture JSON](https://github.com/jinguangyin/Auto-DSTSGN/blob/main/config/individual_3layer_12T.json), [run examples](https://github.com/jinguangyin/Auto-DSTSGN) |
| STPGNN | [configuration](https://github.com/Kongwy5689/STPGNN/blob/main/data/config.json), [training entry](https://github.com/Kongwy5689/STPGNN/blob/main/train.py) |
| ADM-STNODE | see cited publication |
| MVSTL | see cited publication |
| AutoSTF | [six dataset YAML files](https://github.com/tfeilyu/AutoSTF/tree/main/model_settings) |
| MAGCRN | [dataset-specific MAGCRN configuration files](https://github.com/Aazeb/MAGCRN/tree/main/model) |
| LightST | [upstream implementation and dataset configuration directory](https://github.com/lizzyhku/TP/tree/main/model) |
| HyperD | [training entry](https://github.com/ll121202/HyperD/blob/master/train.py), [upstream repository](https://github.com/ll121202/HyperD) |

Benchmarking framework: [BasicTS](https://github.com/GestaltCogTeam/BasicTS).

### 4.1. Common reproduction protocol and training settings

For controlled reproduction, apply the shared settings defined at the beginning of this document. Fit learned preprocessing and graph statistics using training observations only. Use the validation split for model selection and hyperparameter tuning.

| Setting | Controlled reproduction |
| --- | --- |
| Input / prediction | 12 / 12 steps |
| Chronological train / validation / test split | 60 / 20 / 20 |
| Normalization | Training-only Z-score |
| Optimizer (neural baselines) | Adam |
| Training batch size | PEMS07: 8; other datasets: 16 |
| Early stopping | Patience 15; minimum improvement 0.0001 |
| Checkpoint selection | Lowest validation MAE |
| Random seeds | 1, 2, 3 |
| Learning rate | Upstream dataset-specific value; otherwise start at 0.001 |
| Hidden dimension / depth | Upstream architecture-specific values; otherwise consider a width of 64 where applicable |
| Weight decay | Upstream value; otherwise start at 0.0015 |
| Training budget / schedule | Upstream budget and compatible schedule; otherwise 80 epochs and MultiStepLR [25, 45, 65] (suggested factor 0.1) |
| Evaluation | 12-horizon mean MAE, RMSE, MAPE |

Native model-specific losses, graph construction and architectural mechanisms are retained. For architectures requiring additional historical inputs or a different native forecasting horizon, adapt the implementation to the shared protocol and document the adaptation; otherwise identify the protocol difference. For statistical methods, use the shared dataset and evaluation protocol and the method-specific settings in Section 4.3.

### 4.2. Concrete upstream hyperparameter reference table

The named dataset identifies the upstream example, not a claim that its values are optimal for every dataset. WD = weight decay; ES = early-stop patience; — = not established by the cited configuration. The table records native upstream values. For controlled reproduction, use the shared optimizer, training batch size and early-stopping settings in Section 4.1, and prioritize the upstream model-specific hyperparameters.

| Model | Upstream dataset / configuration | Optimizer; learning rate | Batch; max epochs; ES | WD / dropout | Model-specific hyperparameters and schedule |
| --- | --- | --- | --- | --- | --- |
| DCRNN | [METR-LA](https://github.com/liyaguang/DCRNN/blob/master/data/model/dcrnn_la.yaml), [PEMS-BAY](https://github.com/liyaguang/DCRNN/blob/master/data/model/dcrnn_bay.yaml) | Adam; 0.01 | 64; 100; 50 | — / 0 | 2 recurrent layers, 64 units, diffusion order 2, dual random walk, curriculum decay 2000; LR milestones 20/30/40/50, factor 0.1, gradient clip 5 |
| STGCN | [PeMSD7 entry](https://github.com/VeritasYin/STGCN_IJCAI-18/blob/master/main.py) | RMSProp; 0.001 | 50; 50; — | — | Spatial Chebyshev order 3, temporal kernel 3, two blocks [1,32,64] and [64,32,128]; native history 12, horizon 9; adapt output to 12 for the common protocol |
| ASTGCN | [PEMS04](https://github.com/wanhuaiyu/ASTGCN/blob/master/configurations/PEMS04.conf), [PEMS08](https://github.com/wanhuaiyu/ASTGCN/blob/master/configurations/PEMS08.conf) | Adam; 0.001 | 16; 100 (04)/200 (08); — | — | Chebyshev order 3, weekly/daily/recent components 1/1/3; native extra historical inputs differ from a strict 12-step-only protocol |
| GWNet | [METR-LA training defaults](https://github.com/nnzhan/Graph-WaveNet/blob/master/train.py) | —; 0.001 | 64; 100; — | 0.0001 / 0.3 | Hidden channels 32, input features 2, horizon 12, double-transition adjacency; explicitly enable graph convolution and adaptive adjacency for the full model |
| STSGCN | [PEMS04 original MXNet JSON](https://github.com/Davidham3/STSGCN/blob/master/archive/mxnet/config/PEMS04/individual_GLU_mask_emb.json) | Adam; 0.001 | 32; 200; — | — | Embedding 64, four synchronous graph modules with filters [64,64,64] each, GLU, temporal/spatial embeddings and learned mask enabled |
| STFGNN | [PEMS04 JSON](https://github.com/MengzhangLI/STFGNN/blob/master/config/PEMS04/individual_3layer_12T.json) | Adam; 0.001 | 32; 200; — | — | Embedding 64, three modules with filters [64,64,64] each, GLU, temporal/spatial embeddings and mask enabled; spatial and DTW graphs |
| STGODE | [PEMS04 defaults](https://github.com/square-coder/STGODE/blob/master/args.py), [runner](https://github.com/square-coder/STGODE/blob/master/run_stode.py) | AdamW; 0.002 | 16; 200; — | — | SmoothL1 loss; semantic/spatial sigma 0.1/10, thresholds 0.6/0.5; StepLR step 50 factor 0.5; native selection by validation RMSE |
| STG-NCDE | [PEMS04 config](https://github.com/jeongwhanchoi/STG-NCDE/blob/main/model/PEMSD4_GCDE.conf) | —; 0.001 | 64; 100; 15 | 0.001 / — | Hidden and vector-field widths 128/128, node embedding 10, 3 layers, Chebyshev order 2, MAE loss, LR decay disabled |
| DSTAGNN | [PEMS04 config](https://github.com/SYLan2019/DSTAGNN/blob/main/configurations/PEMS04_dstagnn.conf) | —; 0.0001 | 32; 110; — | — | 4 blocks, 3 heads, d_k 32, d_model 512, Chebyshev order 3, spatial/temporal filters 32/32, graph AG, one recent hour |
| STAEformer | [six dataset YAML](https://github.com/XDZhelheim/STAEformer/blob/main/model/STAEformer.yaml) | —; 0.001 | 16; 200–300; 20–30 | dataset-specific / 0.1 | 4 heads, 3 layers, FFN 256, input/TOD/DOW embeddings 24/24/24, adaptive embedding 80; see dataset table below |
| GRAM-ODE | [PEMS08 defaults](https://github.com/zbliu98/GRAM-ODE/blob/main/args.py), [runner](https://github.com/zbliu98/GRAM-ODE/blob/main/run_stode.py) | AdamW; 0.0002 | 64; 200; — | — | Semantic/spatial sigma 0.1/10, thresholds 0.6/0.5; MultiStepLR 15/50/105/145 factor 0.13 |
| PDFormer | [PEMS08 overrides](https://github.com/BUAABIGSCity/PDFormer/blob/master/PeMS08.json), [model defaults](https://github.com/BUAABIGSCity/PDFormer/blob/master/libcity/config/model/traffic_state_pred/PDFormer.json) | AdamW; 0.001 | 16; 200; 50 (default) | 0.05 / 0 (drop path 0.3) | Embedding 64, skip 256, 6 layers, geo/semantic/temporal heads 4/2/2, MLP ratio 4, far-mask 7, Huber delta 2, pre-LN, cosine LR with 5-epoch warmup |
| Auto-DSTSGN | [PEMS08 architecture JSON](https://github.com/jinguangyin/Auto-DSTSGN/blob/main/config/individual_3layer_12T.json) | Adam; 0.001 | 32; 200; — | — | Embedding 64, three modules with filters [64,64,64] each, GLU, temporal/spatial embeddings and mask enabled |
| STPGNN | [training defaults](https://github.com/Kongwy5689/STPGNN/blob/main/train.py), [dataset config](https://github.com/Kongwy5689/STPGNN/blob/main/data/config.json) | —; 0.001 | 64; 200; — | 0.0001 / 0.1 | Hidden 32, embedding 32, graph order 2, CLI Top-K default 175; validate dataset-specific overrides and ensure K is valid for the graph size rather than blindly applying the default |
| AutoSTF | [PEMS04](https://github.com/tfeilyu/AutoSTF/blob/main/model_settings/PEMS04.yaml), [PEMS08](https://github.com/tfeilyu/AutoSTF/blob/main/model_settings/PEMS08.yaml) | —; weight LR 0.001 (04)/0.002 (08), architecture LR 0.001 | 64; —; 30 | weight 0.0001, architecture 0.0003 / — | Hidden/end channels 32/512, 4 temporal and 4 spatial search nodes, 3 linear layers, 1 attention layer, hop 1; both schedules 50/60/70/80 factor 0.01, clip 5 |
| MAGCRN | [PEMS04](https://github.com/Aazeb/MAGCRN/blob/main/model/PEMSD4_MAGCRN.conf), [PEMS08](https://github.com/Aazeb/MAGCRN/blob/main/model/PEMSD8_MAGCRN.conf), [runner](https://github.com/Aazeb/MAGCRN/blob/main/model/Run.py) | Adam; 0.003 (04)/0.005 (08) | 64; 100; 100 | 0 / — | RNN units 64, 2 layers, Chebyshev order 2, 4 attention heads of width 16; embeddings 8/5, filter sizes 9/11, attention blocks 2/1 (04/08); MAE, decay disabled |
| LightST | [author README](https://github.com/lizzyhku/TP) | — | 32 (03/04/08), 64 (07); —; — | — | 3 MLP layers, KL divergence weight 10, spatio-temporal contrastive weight 1; the repository's MTGNN/teacher config is not treated as a verified student-training config |
| HyperD | [PEMS04](https://github.com/ll121202/HyperD/blob/master/baselines/HyperD/PEMS04.py), [PEMS08](https://github.com/ll121202/HyperD/blob/master/baselines/HyperD/PEMS08.py) | Adam; OneCycle max LR 0.005 (04)/0.002 (08) | 64; 100; — | — | Embedding 64, hidden 128, FC width 128/512, alpha 2/0.5, F_low 3/2 (04/08); masked MAE, OneCycle pct_start 0.3, clip 5 |

#### STAEformer dataset-specific upstream settings

| Dataset | Batch | LR | WD | Epochs | ES | LR milestones | Native split |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| PEMS03 | 16 | 0.001 | 0.0005 | 300 | 20 | 15/30/40 | 60/20/20 |
| PEMS04 | 16 | 0.001 | 0.0005 | 300 | 20 | 15/30/50 | 60/20/20 |
| PEMS07 | 16 | 0.001 | 0.001 | 300 | 20 | 15/35/50 | 60/20/20 |
| PEMS08 | 16 | 0.001 | 0.0015 | 300 | 30 | 25/45/65 | 60/20/20 |
| METR-LA | 16 | 0.001 | 0.0003 | 200 | 30 | 20/30 | 70/10/20 |
| PEMS-BAY | 16 | 0.001 | 0.0001 | 300 | 20 | 10/30 | 70/10/20 |

The source YAML marks PEMS03 as requiring further tuning. The speed datasets' native splits must be overridden for a new 60/20/20 comparison.

### 4.3. Proposed starting points where exact upstream settings are unavailable

These are **proposed reproduction settings**, not verified author defaults or historical experimental configurations.

| Model | Concrete starting point | Validation / caveat |
| --- | --- | --- |
| HA | Training-only historical average per sensor and matching weekly 5-minute slot (period 2016); use training-only time-of-day average (period 288) or sensor mean when the matching slot has no observations | No gradient training; choose daily vs weekly seasonality on validation if needed |
| ARIMA | Fit per sensor on training observations; candidate orders (1,0,1), (2,0,1), (1,1,1), (2,1,2); 12-step forecast with history available at forecast origin; maximum optimizer iterations 100 | Choose order by validation MAE; document whether the state is updated causally; no neural batch size or epoch count |
| VAR | Training-only multivariate VAR with candidate lag orders 1, 2, 3, 6, 12; intercept; recursive 12-step forecasting; ridge candidate 0, 0.001, 0.01, 0.1 if needed for ill-conditioned high-dimensional systems | Choose lag and regularization by validation MAE; label regularized VAR explicitly and document solver |
| ADM-STNODE | For a new run, use Adam 0.001, WD 0.0015, batch 16 (PEMS07: 8), 80 epochs, ES 15, seed 1/2/3; preserve the architecture and ODE settings in the cited publication | Architecture-specific dimensions/solver tolerances not verified; obtain them from the original publication or implementation before treating this as a fully specified reproduction |
| MVSTL | For a new run, use Adam 0.001, WD 0.0015, batch 16 (PEMS07: 8), 80 epochs, ES 15, seed 1/2/3; preserve the original fast parallel and serial learning architecture | Exact author architecture and training hyperparameters not verified; refer to the original publication cited in the manuscript before running |
| LightST (unverified training fields) | Suggested LR 0.001, Adam, WD 0.0015, batch 16 (PEMS07: 8), 80 epochs, ES 15, seeds 1/2/3; retain verified 3 MLP layers and loss weights 10/1 | Confirm the student training implementation, teacher checkpoint and additional loss/architecture settings before running |

## 5. MVST-DSSL forecasting results

The following results are summarized from **Tables 2 and 3**.

| Dataset | MAE | RMSE | MAPE (%) |
| --- | ---: | ---: | ---: |
| PEMS03 | 14.51 | 24.13 | 14.25 |
| PEMS04 | 18.13 | 29.67 | 12.33 |
| PEMS07 | 19.88 | 33.06 | 8.18 |
| PEMS08 | **13.31** | **22.93** | **8.74** |
| METR-LA | 3.07 | 6.32 | 8.66 |
| PEMS-BAY | 1.52 | 3.46 | 3.55 |

Both main comparison tables contain the same 15 selected baselines; Appendix A reports the full 23-baseline conventional comparison. MAGCRN, LightST and HyperD appear in Figures 5, 7 and 8, with other comparison models selected for the respective horizon-wise, corrupted-input and computational analyses.

