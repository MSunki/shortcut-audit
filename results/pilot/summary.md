| model | seed | train match | dev acc | aligned acc | reversed acc | gap (aligned-reversed) | swap flip rate | swap prob drop | s/epoch |
|---|---|---|---|---|---|---|---|---|---|
| biased | 0 | 0.90 | 0.736 | 0.934 | 0.334 | +0.600 | 0.653 | 0.562 | 2.8 |
| biased | 1 | 0.90 | 0.721 | 0.928 | 0.284 | +0.644 | 0.691 | 0.598 | 2.6 |
| control | 0 | 0.33 | 1.000 | 1.000 | 0.996 | +0.004 | 0.000 | 0.000 | 2.5 |
| control | 1 | 0.33 | 1.000 | 0.998 | 0.997 | +0.001 | 0.000 | 0.000 | 2.6 |

GPU: Tesla T4
Mean seconds per epoch: 2.6  (8 epochs per run)
Planned training runs: main models (biased + control) x 3 seeds: 6; shortcut-strength ablation (e.g. 4 strengths x 3 seeds): 12
Estimated training time: 18 runs x 8 epochs x 2.6s = 0.11 GPU-hours (add Grad-CAM/auditor passes on top)
