## dice per patient (17 patients, 7 runs)

Friedman over all runs: chi2 = 13.29, p = 0.039

### baseline (difference B - A, Holm over 6 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.002 (-0.034, +0.026) | -0.03 | 8 / 9 of 17 | 0.890 (1.000) | 0.879 (1.000) |
| unet_resnet34 | unet_resnet34_tta | +0.005 (-0.001, +0.011) | +0.37 | 8 / 9 of 17 | 0.284 (1.000) | 0.143 (0.716) |
| unet_resnet34 | ensemble_r34_b2_tta | +0.019 (-0.001, +0.051) | +0.32 | 11 / 6 of 17 | 0.098 (0.492) | 0.149 (0.716) |
| unet_resnet34 | unet_resnet34_2p5d | -0.005 (-0.021, +0.011) | -0.15 | 7 / 10 of 17 | 0.459 (1.000) | 0.535 (1.000) |
| unet_resnet34 | unetplusplus_resnet34 | -0.028 (-0.058, -0.002) | -0.45 | 4 / 13 of 17 | 0.064 (0.383) | 0.079 (0.476) |
| unet_resnet34 | unet_convnext_tiny | +0.029 (-0.014, +0.095) | +0.22 | 10 / 7 of 17 | 0.517 (1.000) | 0.571 (1.000) |

### all pairs (difference B - A, Holm over 21 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.002 (-0.034, +0.026) | -0.03 | 8 / 9 of 17 | 0.890 (1.000) | 0.879 (1.000) |
| unet_resnet34 | unet_resnet34_tta | +0.005 (-0.001, +0.011) | +0.37 | 8 / 9 of 17 | 0.284 (1.000) | 0.143 (1.000) |
| unet_resnet34 | ensemble_r34_b2_tta | +0.019 (-0.001, +0.051) | +0.32 | 11 / 6 of 17 | 0.098 (1.000) | 0.149 (1.000) |
| unet_resnet34 | unet_resnet34_2p5d | -0.005 (-0.021, +0.011) | -0.15 | 7 / 10 of 17 | 0.459 (1.000) | 0.535 (1.000) |
| unet_resnet34 | unetplusplus_resnet34 | -0.028 (-0.058, -0.002) | -0.45 | 4 / 13 of 17 | 0.064 (1.000) | 0.079 (1.000) |
| unet_resnet34 | unet_convnext_tiny | +0.029 (-0.014, +0.095) | +0.22 | 10 / 7 of 17 | 0.517 (1.000) | 0.571 (1.000) |
| unet_efficientnet_b2 | unet_resnet34_tta | +0.007 (-0.017, +0.035) | +0.12 | 11 / 6 of 17 | 0.431 (1.000) | 0.648 (1.000) |
| unet_efficientnet_b2 | ensemble_r34_b2_tta | +0.022 (+0.004, +0.044) | +0.49 | 12 / 5 of 17 | 0.035 (0.661) | 0.020 (0.396) |
| unet_efficientnet_b2 | unet_resnet34_2p5d | -0.003 (-0.027, +0.030) | -0.05 | 4 / 13 of 17 | 0.109 (1.000) | 0.904 (1.000) |
| unet_efficientnet_b2 | unetplusplus_resnet34 | -0.026 (-0.066, +0.002) | -0.33 | 6 / 11 of 17 | 0.145 (1.000) | 0.145 (1.000) |
| unet_efficientnet_b2 | unet_convnext_tiny | +0.031 (-0.009, +0.082) | +0.30 | 9 / 8 of 17 | 0.329 (1.000) | 0.268 (1.000) |
| unet_resnet34_tta | ensemble_r34_b2_tta | +0.015 (-0.003, +0.041) | +0.28 | 10 / 7 of 17 | 0.579 (1.000) | 0.325 (1.000) |
| unet_resnet34_tta | unet_resnet34_2p5d | -0.010 (-0.026, +0.006) | -0.30 | 6 / 11 of 17 | 0.263 (1.000) | 0.235 (1.000) |
| unet_resnet34_tta | unetplusplus_resnet34 | -0.033 (-0.064, -0.005) | -0.50 | 6 / 11 of 17 | 0.051 (0.910) | 0.042 (0.758) |
| unet_resnet34_tta | unet_convnext_tiny | +0.024 (-0.018, +0.087) | +0.19 | 9 / 8 of 17 | 0.963 (1.000) | 0.639 (1.000) |
| ensemble_r34_b2_tta | unet_resnet34_2p5d | -0.025 (-0.048, -0.005) | -0.52 | 3 / 14 of 17 | 0.008 (0.166) | 0.030 (0.563) |
| ensemble_r34_b2_tta | unetplusplus_resnet34 | -0.047 (-0.100, -0.012) | -0.46 | 4 / 13 of 17 | 0.008 (0.166) | 0.003 (0.067) |
| ensemble_r34_b2_tta | unet_convnext_tiny | +0.009 (-0.021, +0.048) | +0.12 | 7 / 10 of 17 | 0.644 (1.000) | 0.727 (1.000) |
| unet_resnet34_2p5d | unetplusplus_resnet34 | -0.022 (-0.061, +0.008) | -0.29 | 11 / 6 of 17 | 0.678 (1.000) | 0.382 (1.000) |
| unet_resnet34_2p5d | unet_convnext_tiny | +0.034 (-0.002, +0.090) | +0.31 | 13 / 4 of 17 | 0.071 (1.000) | 0.120 (1.000) |
| unetplusplus_resnet34 | unet_convnext_tiny | +0.056 (+0.003, +0.142) | +0.33 | 10 / 7 of 17 | 0.145 (1.000) | 0.066 (1.000) |

## tumor_dice per patient (17 patients, 7 runs)

Friedman over all runs: chi2 = 12.10, p = 0.060

### baseline (difference B - A, Holm over 6 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.017 (-0.056, +0.015) | -0.22 | 7 / 10 of 17 | 0.548 (1.000) | 0.432 (1.000) |
| unet_resnet34 | unet_resnet34_tta | +0.007 (+0.000, +0.015) | +0.45 | 10 / 7 of 17 | 0.207 (1.000) | 0.084 (0.501) |
| unet_resnet34 | ensemble_r34_b2_tta | +0.013 (-0.011, +0.044) | +0.21 | 8 / 9 of 17 | 0.517 (1.000) | 0.498 (1.000) |
| unet_resnet34 | unet_resnet34_2p5d | -0.009 (-0.037, +0.019) | -0.15 | 6 / 11 of 17 | 0.579 (1.000) | 0.540 (1.000) |
| unet_resnet34 | unetplusplus_resnet34 | -0.038 (-0.079, -0.001) | -0.45 | 6 / 11 of 17 | 0.145 (0.873) | 0.087 (0.501) |
| unet_resnet34 | unet_convnext_tiny | +0.035 (-0.010, +0.102) | +0.27 | 10 / 7 of 17 | 0.263 (1.000) | 0.318 (1.000) |

### all pairs (difference B - A, Holm over 21 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.017 (-0.056, +0.015) | -0.22 | 7 / 10 of 17 | 0.548 (1.000) | 0.432 (1.000) |
| unet_resnet34 | unet_resnet34_tta | +0.007 (+0.000, +0.015) | +0.45 | 10 / 7 of 17 | 0.207 (1.000) | 0.084 (1.000) |
| unet_resnet34 | ensemble_r34_b2_tta | +0.013 (-0.011, +0.044) | +0.21 | 8 / 9 of 17 | 0.517 (1.000) | 0.498 (1.000) |
| unet_resnet34 | unet_resnet34_2p5d | -0.009 (-0.037, +0.019) | -0.15 | 6 / 11 of 17 | 0.579 (1.000) | 0.540 (1.000) |
| unet_resnet34 | unetplusplus_resnet34 | -0.038 (-0.079, -0.001) | -0.45 | 6 / 11 of 17 | 0.145 (1.000) | 0.087 (1.000) |
| unet_resnet34 | unet_convnext_tiny | +0.035 (-0.010, +0.102) | +0.27 | 10 / 7 of 17 | 0.263 (1.000) | 0.318 (1.000) |
| unet_efficientnet_b2 | unet_resnet34_tta | +0.024 (-0.006, +0.061) | +0.33 | 12 / 5 of 17 | 0.190 (1.000) | 0.193 (1.000) |
| unet_efficientnet_b2 | ensemble_r34_b2_tta | +0.030 (+0.009, +0.055) | +0.60 | 13 / 4 of 17 | 0.013 (0.270) | 0.009 (0.195) |
| unet_efficientnet_b2 | unet_resnet34_2p5d | +0.008 (-0.029, +0.054) | +0.08 | 8 / 9 of 17 | 0.611 (1.000) | 0.790 (1.000) |
| unet_efficientnet_b2 | unetplusplus_resnet34 | -0.021 (-0.063, +0.014) | -0.25 | 7 / 10 of 17 | 0.329 (1.000) | 0.341 (1.000) |
| unet_efficientnet_b2 | unet_convnext_tiny | +0.052 (+0.008, +0.107) | +0.46 | 13 / 4 of 17 | 0.040 (0.791) | 0.046 (0.787) |
| unet_resnet34_tta | ensemble_r34_b2_tta | +0.006 (-0.017, +0.035) | +0.10 | 9 / 8 of 17 | 0.890 (1.000) | 0.762 (1.000) |
| unet_resnet34_tta | unet_resnet34_2p5d | -0.016 (-0.040, +0.007) | -0.32 | 5 / 12 of 17 | 0.263 (1.000) | 0.211 (1.000) |
| unet_resnet34_tta | unetplusplus_resnet34 | -0.045 (-0.085, -0.009) | -0.54 | 7 / 10 of 17 | 0.098 (1.000) | 0.037 (0.707) |
| unet_resnet34_tta | unet_convnext_tiny | +0.028 (-0.015, +0.091) | +0.23 | 12 / 5 of 17 | 0.306 (1.000) | 0.501 (1.000) |
| ensemble_r34_b2_tta | unet_resnet34_2p5d | -0.022 (-0.055, +0.012) | -0.30 | 4 / 13 of 17 | 0.071 (1.000) | 0.229 (1.000) |
| ensemble_r34_b2_tta | unetplusplus_resnet34 | -0.051 (-0.106, -0.007) | -0.47 | 5 / 12 of 17 | 0.051 (0.960) | 0.039 (0.710) |
| ensemble_r34_b2_tta | unet_convnext_tiny | +0.022 (-0.010, +0.062) | +0.27 | 11 / 6 of 17 | 0.306 (1.000) | 0.310 (1.000) |
| unet_resnet34_2p5d | unetplusplus_resnet34 | -0.029 (-0.076, +0.011) | -0.31 | 9 / 8 of 17 | 0.782 (1.000) | 0.267 (1.000) |
| unet_resnet34_2p5d | unet_convnext_tiny | +0.044 (-0.001, +0.104) | +0.38 | 11 / 6 of 17 | 0.145 (1.000) | 0.105 (1.000) |
| unetplusplus_resnet34 | unet_convnext_tiny | +0.073 (+0.011, +0.160) | +0.43 | 12 / 5 of 17 | 0.064 (1.000) | 0.030 (0.603) |

With few patients the tests have low power: a large p-value is not evidence that two runs are equal.
