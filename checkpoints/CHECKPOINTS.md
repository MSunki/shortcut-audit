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

## Shortcut-strength models (ablation)

Stored on Google Drive: `shortcut-audit-runs/models_final/strength/`. Same deterministic training; only the training background/shape match rate differs.

| file | sha256 |
|---|---|
| biased_p60_seed0.pt | 42171efe45c2f8c3b24faecb69718195675f32ff6e67ae6a853e51bd79ec3e02 |
| biased_p60_seed1.pt | 0325d291bee6d2976f5332e4f427dd583b6e54c515dc40caa5439c0d0b56e485 |
| biased_p60_seed2.pt | 149875e5a11d43bc66f63256fd29af812a9b8048a5ffdc74b942f3089dcfb9b1 |
| biased_p75_seed0.pt | 47bbf11f60fef588ab3900692ba01da5364711a73e21ad07d6bbf7c6b2398943 |
| biased_p75_seed1.pt | e20cabbef0ea11c62a3b09c0ef82018cda4f8359e6413f47ab841cf0f8188ba3 |
| biased_p75_seed2.pt | a58c40a7fae13e6312f75f917b9fdbc6f91267fce5463e2ac707f5f0af1c475b |
| biased_p97_seed0.pt | 6362feb195838efa49841c3e5323f643b7379c4362a2b9577989c75a2379e81c |
| biased_p97_seed1.pt | af009529846e45bdbb3bafb08f1e8e26ed59dafcdb5484b37ddb85da942597e6 |
| biased_p97_seed2.pt | 970635ae6b3872cc21420b436c453a35d5e4c8e28b1ded30cdc644b5a496a904 |
