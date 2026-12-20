# DRAD for Hourly Distribution Grid Loss Anomaly Detection

This repository contains the DRAD model, the Grid 1 reference annotations, and the mixed line-loss simulation benchmark used in the accompanying study.

## Contents

| Path | Description |
|---|---|
| `models/ra_bigru_vae.py` | Residual decomposition and bidirectional GRU variational model |
| `models/MSFE.py` | Multi-scale feature extraction and attention |
| `models/innovations/loss_functions.py` | Reconstruction, KL divergence, and temporal-consistency training objective |
| `data/grid1_reference_labels.csv` | Archived Grid 1 time stamps, binary reference labels, and chronological split membership |
| `data/mixed/` | Compressed mixed-simulation input table, intervention records, and generation settings |
| `experiments/run_pandapower_detection.py` | Training, validation-based threshold selection, and pointwise evaluation |

## Data

**Grid 1.** The upstream observations come from the [Grid Loss Prediction Dataset on Kaggle](https://www.kaggle.com/datasets/trnderenergikraft/grid-loss-time-series-dataset), published by TrønderEnergi Kraft AS. The annotation table contains 16,767 observations and 2,508 flagged points (14.96%). The labels are retrospective reference annotations. The study did not have independently verified utility incident records for these timestamps. The table provides time stamps and labels for inspection and does not supply the legacy engineered feature matrix. That matrix is required to reproduce the historical Grid 1 input configuration.

| Split | Observations | Reference anomalies |
|---|---:|---:|
| Training | 10,060 | 1,076 |
| Validation | 3,353 | 343 |
| Test | 3,354 | 1,089 |

**Mixed simulation.** An IEEE 33-bus pandapower system was driven by load profiles derived from hourly source data. The intervention combines a 5–8% source-voltage reduction with 5.4–9% downstream metering underreporting at the same sampled observation. The event log determines the binary labels. The CSV contains 5,116 observations and 255 injected anomalies (4.98%). The chronological split sizes are 3,581, 767, and 768. After windowing within each grid and split, the test evaluation covers 741 scored positions, including 37 injected anomalies. The simulation measures detection under specified interventions. The upstream LineRCA generator and the project-specific preparation scripts are documented separately. [LineRCA](https://github.com/MXy1128/LineRCA)

The public mixed-simulation input table retains the original rows and the fields required by the documented benchmark. The generation metadata describes the full simulator export. The runner reads the compressed CSV directly. Optional experiments that require additional simulator channels need the full export.

## Run the mixed benchmark

Use Python 3.9 and install the dependencies from the repository root. Select a compatible PyTorch build for the local CPU or CUDA environment if needed.

```bash
python -m pip install -r requirements.txt
python experiments/run_pandapower_detection.py runs/mixed_smoke --data data/mixed --seeds 42 --epochs 1 --conditional-residuals --ellipsoid-tc --physical-fusion
```

The one-epoch run checks installation and data loading. For the five-seed experiment, use a fresh output directory.

```bash
python experiments/run_pandapower_detection.py runs/mixed_five_seeds --data data/mixed --seeds 42 123 2024 2025 3407 --epochs 800 --early-patience 7 --conditional-residuals --ellipsoid-tc --physical-fusion
```

The run saves `metrics.csv`, training histories, logs, and pointwise prediction files. ROC-AUC, PR-AUC (average precision), precision, recall, F1, and accuracy are reported as proportions. The threshold is calibrated on the validation split and each test prediction is made from its own score.

The manuscript's DRAD mixed-benchmark row corresponds to `DRADEllipsoidTCPhysicalFusion` in the result file. This score combines the model output with a shared physical score based on the feeder input–metered load difference and voltage. The runner also reports the model-only score, the distance to the ellipsoid reference, and physical controls. The conditional reference uses normal training labels. Code for the external baseline suite is outside the scope of this release.
