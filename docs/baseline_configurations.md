# Conventional Traffic Benchmark Configurations

This index records the **six conventional traffic-forecasting benchmarks** and the MVST-DSSL settings stated in Sections 3.3, 4.1–4.3 and 4.8 of the revised manuscript. It distinguishes manuscript settings from external baseline reference implementations. Upstream defaults must not be treated as evidence of the exact parameters of a reported run.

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

## 2. MVST-DSSL hyperparameters from the manuscript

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
| SSPM reconstruction loss (Sec. 3.5, Eq. 21) | **Masked MAE** on valid randomly masked historical targets; **not MSE** |
| PDG-CL contrastive loss (Sec. 3.6) | InfoNCE (cross-entropy) |
| Reconstruction / contrastive loss weights | 0.05 / 0.10 |
| Optimizer / initial learning rate / weight decay | Adam / 0.001 / 0.0015 |
| LR schedule | MultiStepLR: milestones [25, 45, 65] |
| Batch size | PEMS07: 8; remaining conventional datasets: 16 |
| Max epochs / early-stopping patience / minimum improvement | 80 / 15 / 0.0001 |
| Validation selection | Lowest validation MAE |
| Reported runs | Three seeds: 1, 2, 3; arithmetic mean of three results |

The joint objective in Sec. 3.7 is `L_total = L_pred + 0.05 * L_recon + 0.10 * L_cl`. The forecasting loss and SSPM reconstruction loss are separate masked-MAE calculations: the latter is evaluated as `masked_mae(ssl_pred, ssl_true)` over valid selected historical targets. In the PeMS configurations `CFG.NULL_VAL = 0.0` is specified. The model returns `(forecast, (ssl_pred, ssl_true), cl_loss)`; a compatible adapted runner must unpack this tuple and combine all three terms. The existing `CFG.TRAIN.LOSS = masked_mae` setting alone does not guarantee the installed BasicTS runner processes the two auxiliary objectives.

The hidden-dimension sensitivity experiment in Sec. 4.8 tests {16, 32, 64, 128, 256} on PEMS04, PEMS08 and METR-LA and selects 64 for the displayed comparison. Other internal embedding and decoder dimensions are not interchangeable with the Transformer FFN width.

## 3. Conventional model configuration and data preparation paths

| Dataset | MVST-DSSL config | FFN / layers / input mask / train batch | Graph edge-drop setting |
| --- | --- | --- | --- |
| PEMS03 | [PEMS03.py](../baselines/MVST-DSSL/PEMS03.py) | 64 / 2 / 0.10 / 16 | 0.10 (distributed default; paper does not specify the selected value for this dataset) |
| PEMS04 | [PEMS04.py](../baselines/MVST-DSSL/PEMS04.py) | 64 / 2 / 0.10 / 16 | 0.15 |
| PEMS07 | [PEMS07.py](../baselines/MVST-DSSL/PEMS07.py) | 64 / 2 / 0.10 / 8 | 0.10 (distributed default; paper does not specify the selected value for this dataset) |
| PEMS08 | [PEMS08.py](../baselines/MVST-DSSL/PEMS08.py) | 64 / 2 / 0.10 / 16 | 0.10 |
| METR-LA | [METR-LA.py](../baselines/MVST-DSSL/METR-LA.py) | 64 / 2 / 0.10 / 16 | 0.10 (sensitivity study) |
| PEMS-BAY | [PEMS-BAY.py](../baselines/MVST-DSSL/PEMS-BAY.py) | 64 / 2 / 0.10 / 16 | 0.10 (reference default only; the dataset-specific selected value is not stated in the paper) |

Architecture source: [MVST-DSSL.py](../baselines/MVST-DSSL/arch/MVST-DSSL.py). Its historical class identifier is `DSTRformer`. Training entry point: [experiments/train.py](../experiments/train.py), flags `--cfg` / `-c` and `--gpus` / `-g`.

Data preparation: [PEMS03](../scripts/data_preparation/PEMS03/generate_training_data.py), [PEMS04](../scripts/data_preparation/PEMS04/generate_training_data.py), [PEMS07](../scripts/data_preparation/PEMS07/generate_training_data.py), [PEMS08](../scripts/data_preparation/PEMS08/generate_training_data.py), [METR-LA](../scripts/data_preparation/METR-LA/generate_training_data.py), [PEMS-BAY](../scripts/data_preparation/PEMS-BAY/generate_training_data.py).

For the speed datasets, the [METR-LA data-generation script](../scripts/data_preparation/METR-LA/generate_training_data.py) and [PEMS-BAY data-generation script](../scripts/data_preparation/PEMS-BAY/generate_training_data.py) set the chronological train/validation/test proportions to **0.6/0.2/0.2** and generate exactly **three channels: normalized speed, time-of-day and day-of-week**. They use the shared training-only Z-score transformation and retain 12/12 forecasting windows. The newly added speed model configurations use 207 and 325 nodes respectively, with the same paper-specified common MVST-DSSL parameters as the four flow benchmarks. For PEMS-BAY, the graph perturbation value **0.10 is a reference default**, not a value claimed to have been selected in the published experiment. Files prepared before the script correction must be regenerated to match the documented protocol.

These six configuration files have been **aligned to the parameter declarations in the revised manuscript** and common repository code conventions; they are not archived per-run settings or evidence that the final reported metrics were newly reproduced. Each starts with seed 1; seeds 2 and 3 require separate runs. The adapted runner's handling of all three losses, including masked-MAE reconstruction, and the early-stopping criterion must be verified before claiming end-to-end reproduction.

## 4. Baseline reference implementations

The links below point to upstream implementations, example configuration files or paper descriptions for the conventional comparison set. They are reference resources, not claims that every model was rerun using the linked defaults. A paper-reported result and a locally reproduced result must be distinguished at the dataset/result level. A dash indicates that an exact configuration reference has not been established here.

| Model | Upstream reference / configuration entry |
| --- | --- |
| HA | [DCRNN paper, Appendix E](https://arxiv.org/abs/1707.01926): seasonal historical average; exact seasonal window of the local comparison not established |
| ARIMA | [DCRNN paper, Appendix E](https://arxiv.org/abs/1707.01926): ARIMA reference variant; actual local order not established |
| VAR | [DCRNN paper, Appendix E](https://arxiv.org/abs/1707.01926): VAR reference variant; actual local lag order not established |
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
| ADM-STNODE | Original paper cited in the manuscript; exact configuration not established |
| MVSTL | Original paper cited in the manuscript; exact configuration not established |
| AutoSTF | [six dataset YAML files](https://github.com/tfeilyu/AutoSTF/tree/main/model_settings) |
| MAGCRN | [dataset-specific MAGCRN configuration files](https://github.com/Aazeb/MAGCRN/tree/main/model) |
| LightST | [upstream implementation and dataset configuration directory](https://github.com/lizzyhku/TP/tree/main/model) |
| HyperD | [training entry](https://github.com/ll121202/HyperD/blob/master/train.py), [upstream repository](https://github.com/ll121202/HyperD) |

Additional benchmark reference: [BasicTS](https://github.com/GestaltCogTeam/BasicTS). Its current version should not be assumed identical to the version used by a historical run.

## 5. Reported MVST-DSSL conventional-benchmark results

The values below reproduce the manuscript's final **Tables 2 and 3**; they are not results of new executions of the source code.

| Dataset | MAE | RMSE | MAPE (%) |
| --- | ---: | ---: | ---: |
| PEMS03 | 14.51 | 24.13 | 14.25 |
| PEMS04 | 18.13 | 29.67 | 12.33 |
| PEMS07 | 19.88 | 33.06 | 8.18 |
| PEMS08 | **13.31** | **22.93** | **8.74** |
| METR-LA | 3.07 | 6.32 | 8.66 |
| PEMS-BAY | 1.52 | 3.46 | 3.55 |

Both main comparison tables contain the same 15 selected baselines; Appendix A reports the full 23-baseline conventional comparison. MAGCRN, LightST and HyperD appear in Figures 5, 7 and 8, with other comparison models selected for the respective horizon-wise, corrupted-input and computational analyses.

## 6. Effective run-record requirements

For each locally reproduced model-dataset combination, the run manifest should identify:

- model, dataset, result origin (local reproduction or published result), implementation URL and immutable revision;
- effective configuration file and execution command, including command-line overrides;
- chronological split, scaler fitting scope, input and output lengths, metric aggregation and null-value handling;
- architecture-specific settings (e.g., hidden channels, layer count, graph order, attention heads);
- optimizer, initial learning rate, learning-rate schedule, weight decay, batch size, epoch budget, early stopping and checkpoint criterion;
- random seeds, aggregation across runs and checkpoint/test record identifiers.

For a published result, record the paper, table and dataset-specific protocol instead of inventing a local training configuration. Upstream reference defaults must be distinguished from effective run parameters.

This index supports locating reference settings; it does not substitute for the effective experiment manifests or independently validate the reported results.
