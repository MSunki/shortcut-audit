# Checkpoints

## Final models (use these for all final results)

Stored on Google Drive: `shortcut-audit-runs/models_final/`. Trained deterministically (cuDNN deterministic, CUBLAS_WORKSPACE_CONFIG=:4096:8), 8 epochs, torch 2.14.1+cu130, Tesla T4. Retraining the same seed reproduces identical weights (checked).

| file | aligned acc | reversed acc | swap flip rate | sha256 |
|---|---|---|---|---|
| biased_seed0.pt | 0.934 | 0.331 | 0.639 | 0495079ca8639f5fd09af15236e416eee4401ef57e0e5079684df19c67fcfb61 |
| biased_seed1.pt | 0.927 | 0.286 | 0.689 | 70e79f4383b857c1c15198cad417caf0a24054b7237bed6e69078bf3bd363dfb |
| biased_seed2.pt | 0.932 | 0.345 | 0.639 | 50158fdb88f19dc5c99c08257aa4cd35b62d0fd9de094dda3efaad9371c5dfbe |
| control_seed0.pt | 1.000 | 0.996 | 0.000 | 6cac1809053f099ddfcb1ed2407c16c567edd17024b181a1a008db10c4da52a0 |
| control_seed1.pt | 0.999 | 0.997 | 0.000 | 5e9058b48ab9d0c3d3de6b1d023b9ca2a481310353a471a25f8a5ac43b1e3004 |
| control_seed2.pt | 1.000 | 0.998 | 0.000 | 077202c330798466903d53ea0f0c41b2619e87c23b6f7c4fd61849929133030e |

## Earlier checkpoints (superseded)

Weeks 2-4 used seed-0 checkpoints trained before training was deterministic. Two different seed-0 sets existed: week 3 (tag `week3`) used `biased_seed0.pt` sha256 5e49e39a..., week 4 (tag `week4`) used sha256 c5f990d4.... Their results are kept for the record only.
