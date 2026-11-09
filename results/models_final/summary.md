| model | seed | train match | dev acc | aligned acc | reversed acc | gap (aligned-reversed) | swap flip rate | swap prob drop | s/epoch |
|---|---|---|---|---|---|---|---|---|---|
| biased | 0 | 0.90 | 0.738 | 0.934 | 0.331 | +0.603 | 0.639 | 0.557 | 2.2 |
| biased | 1 | 0.90 | 0.721 | 0.927 | 0.286 | +0.641 | 0.689 | 0.595 | 2.3 |
| biased | 2 | 0.90 | 0.739 | 0.932 | 0.345 | +0.587 | 0.639 | 0.549 | 2.3 |
| control | 0 | 0.33 | 0.999 | 1.000 | 0.996 | +0.004 | 0.000 | -0.000 | 2.3 |
| control | 1 | 0.33 | 1.000 | 0.999 | 0.997 | +0.002 | 0.000 | -0.000 | 2.3 |
| control | 2 | 0.33 | 1.000 | 1.000 | 0.998 | +0.002 | 0.000 | -0.000 | 2.3 |

GPU: Tesla T4
Mean seconds per epoch: 2.3  (8 epochs per run)
Planned training runs: main models (biased + control) x 3 seeds: 6; shortcut-strength ablation (e.g. 4 strengths x 3 seeds): 12
Estimated training time: 18 runs x 8 epochs x 2.3s = 0.09 GPU-hours (add Grad-CAM/auditor passes on top)
