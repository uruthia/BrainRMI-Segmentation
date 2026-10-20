## dice per patient (17 patients, 4 runs)

Friedman over all runs: chi2 = 3.56, p = 0.312

### baseline (difference B - A, Holm over 3 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.002 (-0.034, +0.026) | -0.03 | 8 / 9 of 17 | 0.890 (0.890) | 0.879 (0.879) |
| unet_resnet34 | unet_resnet34_tta | +0.005 (-0.001, +0.011) | +0.37 | 8 / 9 of 17 | 0.284 (0.568) | 0.143 (0.429) |
| unet_resnet34 | ensemble_r34_b2_tta | +0.019 (-0.001, +0.051) | +0.32 | 11 / 6 of 17 | 0.098 (0.295) | 0.149 (0.429) |

### all pairs (difference B - A, Holm over 6 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.002 (-0.034, +0.026) | -0.03 | 8 / 9 of 17 | 0.890 (1.000) | 0.879 (1.000) |
| unet_resnet34 | unet_resnet34_tta | +0.005 (-0.001, +0.011) | +0.37 | 8 / 9 of 17 | 0.284 (1.000) | 0.143 (0.716) |
| unet_resnet34 | ensemble_r34_b2_tta | +0.019 (-0.001, +0.051) | +0.32 | 11 / 6 of 17 | 0.098 (0.492) | 0.149 (0.716) |
| unet_efficientnet_b2 | unet_resnet34_tta | +0.007 (-0.017, +0.035) | +0.12 | 11 / 6 of 17 | 0.431 (1.000) | 0.648 (1.000) |
| unet_efficientnet_b2 | ensemble_r34_b2_tta | +0.022 (+0.004, +0.044) | +0.49 | 12 / 5 of 17 | 0.035 (0.209) | 0.020 (0.119) |
| unet_resnet34_tta | ensemble_r34_b2_tta | +0.015 (-0.003, +0.041) | +0.28 | 10 / 7 of 17 | 0.579 (1.000) | 0.325 (0.976) |

## tumor_dice per patient (17 patients, 4 runs)

Friedman over all runs: chi2 = 4.62, p = 0.202

### baseline (difference B - A, Holm over 3 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.017 (-0.056, +0.015) | -0.22 | 7 / 10 of 17 | 0.548 (1.000) | 0.432 (0.864) |
| unet_resnet34 | unet_resnet34_tta | +0.007 (+0.000, +0.015) | +0.45 | 10 / 7 of 17 | 0.207 (0.621) | 0.084 (0.251) |
| unet_resnet34 | ensemble_r34_b2_tta | +0.013 (-0.011, +0.044) | +0.21 | 8 / 9 of 17 | 0.517 (1.000) | 0.498 (0.864) |

### all pairs (difference B - A, Holm over 6 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.017 (-0.056, +0.015) | -0.22 | 7 / 10 of 17 | 0.548 (1.000) | 0.432 (1.000) |
| unet_resnet34 | unet_resnet34_tta | +0.007 (+0.000, +0.015) | +0.45 | 10 / 7 of 17 | 0.207 (0.950) | 0.084 (0.418) |
| unet_resnet34 | ensemble_r34_b2_tta | +0.013 (-0.011, +0.044) | +0.21 | 8 / 9 of 17 | 0.517 (1.000) | 0.498 (1.000) |
| unet_efficientnet_b2 | unet_resnet34_tta | +0.024 (-0.006, +0.061) | +0.33 | 12 / 5 of 17 | 0.190 (0.950) | 0.193 (0.773) |
| unet_efficientnet_b2 | ensemble_r34_b2_tta | +0.030 (+0.009, +0.055) | +0.60 | 13 / 4 of 17 | 0.013 (0.077) | 0.009 (0.056) |
| unet_resnet34_tta | ensemble_r34_b2_tta | +0.006 (-0.017, +0.035) | +0.10 | 9 / 8 of 17 | 0.890 (1.000) | 0.762 (1.000) |

With few patients the tests have low power: a large p-value is not evidence that two runs are equal.
