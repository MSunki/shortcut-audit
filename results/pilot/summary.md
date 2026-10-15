| model | seed | train match | dev acc | aligned acc | reversed acc | gap (aligned-reversed) | swap flip rate | swap prob drop | s/epoch |
|---|---|---|---|---|---|---|---|---|---|
| biased | 0 | 0.90 | 0.738 | 0.933 | 0.341 | +0.592 | 0.636 | 0.552 | 2.9 |
| biased | 1 | 0.90 | 0.719 | 0.927 | 0.285 | +0.642 | 0.698 | 0.599 | 2.7 |
| control | 0 | 0.33 | 1.000 | 1.000 | 0.995 | +0.005 | 0.000 | 0.000 | 2.7 |
| control | 1 | 0.33 | 1.000 | 0.998 | 0.996 | +0.002 | 0.000 | -0.000 | 2.8 |

GPU: Tesla T4
Mean seconds per epoch: 2.8  (8 epochs per run)
Planned training runs: main models (biased + control) x 3 seeds: 6; shortcut-strength ablation (e.g. 4 strengths x 3 seeds): 12
Estimated training time: 18 runs x 8 epochs x 2.8s = 0.11 GPU-hours (add Grad-CAM/auditor passes on top)
