# Synthetic pilot

Reference macro AUROC (patient-disjoint): **0.989**

| device strength | AUROC | ΔAUROC | attribution drift | entropy shift |
|---:|---:|---:|---:|---:|
| 0.00 | 0.993 | +0.004 | 0.0351 | 0.0025 |
| 0.50 | 0.883 | -0.106 | 0.1161 | 0.0041 |
| 1.00 | 0.765 | -0.224 | 0.1305 | 0.0043 |
| 1.50 | 0.636 | -0.353 | 0.1500 | 0.0022 |
| 2.00 | 0.568 | -0.421 | 0.1248 | 0.0002 |
| 2.50 | 0.558 | -0.431 | 0.1462 | 0.0006 |
| 3.00 | 0.567 | -0.422 | 0.1535 | 0.0020 |
| 4.00 | 0.520 | -0.469 | 0.1567 | 0.0000 |

| detector | detection AUROC |
|---|---:|
| attribution_drift_mean | 1.000 |
| attribution_drift_max | 1.000 |
| entropy_shift | 0.286 |
| confidence_shift | 0.286 |

Cart probe AUROC (waveform → device): **0.969**
Cart share of prediction variance: **0.031**; subject share: **0.864**
Deletion AUROC (IG) 0.255 vs random 0.829
