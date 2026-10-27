## dice per patient (17 patients, 6 runs)

Friedman over all runs: chi2 = 42.78, p = 0.000

Nemenyi post-hoc: average ranks over 17 patients (1 = best), critical difference CD = 1.83 (alpha = 0.05). Runs farther apart than CD differ significantly.

| Run | Average rank |
|---|---|
| transunet_r50_vit_b16_tuned | 2.41 |
| unet_efficientnet_b2 | 2.59 |
| unet_resnet34 | 2.71 |
| attention_unet_resnet34_tuned | 3.41 |
| unetr_vit_b16_tuned | 3.94 |
| threshold_zscore | 5.94 |

Groups with no significant difference inside: transunet_r50_vit_b16_tuned, unet_efficientnet_b2, unet_resnet34, attention_unet_resnet34_tuned, unetr_vit_b16_tuned

### baseline (difference B - A, Holm over 5 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.002 (-0.034, +0.026) | -0.03 | 8 / 9 of 17 | 0.890 (0.917) | 0.879 (1.000) |
| unet_resnet34 | attention_unet_resnet34_tuned | -0.018 (-0.048, +0.010) | -0.28 | 6 / 11 of 17 | 0.284 (0.852) | 0.286 (1.000) |
| unet_resnet34 | transunet_r50_vit_b16_tuned | +0.026 (-0.012, +0.076) | +0.26 | 9 / 8 of 17 | 0.459 (0.917) | 0.350 (1.000) |
| unet_resnet34 | unetr_vit_b16_tuned | -0.012 (-0.036, +0.017) | -0.21 | 6 / 11 of 17 | 0.159 (0.638) | 0.420 (1.000) |
| unet_resnet34 | threshold_zscore | -0.384 (-0.487, -0.291) | -1.78 | 0 / 17 of 17 | 0.000 (0.000) | 0.000 (0.000) |

### all pairs (difference B - A, Holm over 15 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.002 (-0.034, +0.026) | -0.03 | 8 / 9 of 17 | 0.890 (1.000) | 0.879 (1.000) |
| unet_resnet34 | attention_unet_resnet34_tuned | -0.018 (-0.048, +0.010) | -0.28 | 6 / 11 of 17 | 0.284 (1.000) | 0.286 (1.000) |
| unet_resnet34 | transunet_r50_vit_b16_tuned | +0.026 (-0.012, +0.076) | +0.26 | 9 / 8 of 17 | 0.459 (1.000) | 0.350 (1.000) |
| unet_resnet34 | unetr_vit_b16_tuned | -0.012 (-0.036, +0.017) | -0.21 | 6 / 11 of 17 | 0.159 (1.000) | 0.420 (1.000) |
| unet_resnet34 | threshold_zscore | -0.384 (-0.487, -0.291) | -1.78 | 0 / 17 of 17 | 0.000 (0.000) | 0.000 (0.000) |
| unet_efficientnet_b2 | attention_unet_resnet34_tuned | -0.016 (-0.070, +0.039) | -0.13 | 6 / 11 of 17 | 0.329 (1.000) | 0.573 (1.000) |
| unet_efficientnet_b2 | transunet_r50_vit_b16_tuned | +0.028 (-0.010, +0.077) | +0.29 | 8 / 9 of 17 | 0.517 (1.000) | 0.309 (1.000) |
| unet_efficientnet_b2 | unetr_vit_b16_tuned | -0.010 (-0.035, +0.026) | -0.15 | 4 / 13 of 17 | 0.045 (0.358) | 0.646 (1.000) |
| unet_efficientnet_b2 | threshold_zscore | -0.382 (-0.480, -0.298) | -1.91 | 0 / 17 of 17 | 0.000 (0.000) | 0.000 (0.000) |
| attention_unet_resnet34_tuned | transunet_r50_vit_b16_tuned | +0.044 (+0.003, +0.111) | +0.33 | 12 / 5 of 17 | 0.035 (0.313) | 0.053 (0.475) |
| attention_unet_resnet34_tuned | unetr_vit_b16_tuned | +0.006 (-0.030, +0.055) | +0.06 | 6 / 11 of 17 | 0.263 (1.000) | 0.911 (1.000) |
| attention_unet_resnet34_tuned | threshold_zscore | -0.366 (-0.473, -0.261) | -1.55 | 1 / 16 of 17 | 0.000 (0.000) | 0.000 (0.000) |
| transunet_r50_vit_b16_tuned | unetr_vit_b16_tuned | -0.038 (-0.063, -0.018) | -0.75 | 2 / 15 of 17 | 0.001 (0.011) | 0.001 (0.009) |
| transunet_r50_vit_b16_tuned | threshold_zscore | -0.410 (-0.510, -0.319) | -1.96 | 0 / 17 of 17 | 0.000 (0.000) | 0.000 (0.000) |
| unetr_vit_b16_tuned | threshold_zscore | -0.372 (-0.471, -0.283) | -1.79 | 0 / 17 of 17 | 0.000 (0.000) | 0.000 (0.000) |

## tumor_dice per patient (17 patients, 6 runs)

Friedman over all runs: chi2 = 36.87, p = 0.000

Nemenyi post-hoc: average ranks over 17 patients (1 = best), critical difference CD = 1.83 (alpha = 0.05). Runs farther apart than CD differ significantly.

| Run | Average rank |
|---|---|
| transunet_r50_vit_b16_tuned | 2.12 |
| unet_resnet34 | 2.88 |
| unet_efficientnet_b2 | 3.06 |
| attention_unet_resnet34_tuned | 3.29 |
| unetr_vit_b16_tuned | 3.94 |
| threshold_zscore | 5.71 |

Groups with no significant difference inside: transunet_r50_vit_b16_tuned, unet_resnet34, unet_efficientnet_b2, attention_unet_resnet34_tuned, unetr_vit_b16_tuned; unetr_vit_b16_tuned, threshold_zscore

### baseline (difference B - A, Holm over 5 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.017 (-0.056, +0.015) | -0.22 | 7 / 10 of 17 | 0.548 (1.000) | 0.432 (1.000) |
| unet_resnet34 | attention_unet_resnet34_tuned | -0.010 (-0.042, +0.022) | -0.14 | 8 / 9 of 17 | 0.678 (1.000) | 0.585 (1.000) |
| unet_resnet34 | transunet_r50_vit_b16_tuned | +0.040 (-0.004, +0.092) | +0.38 | 10 / 7 of 17 | 0.207 (0.828) | 0.151 (0.603) |
| unet_resnet34 | unetr_vit_b16_tuned | -0.008 (-0.034, +0.023) | -0.13 | 6 / 11 of 17 | 0.263 (0.828) | 0.621 (1.000) |
| unet_resnet34 | threshold_zscore | -0.252 (-0.379, -0.130) | -0.92 | 1 / 16 of 17 | 0.002 (0.008) | 0.001 (0.005) |

### all pairs (difference B - A, Holm over 15 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.017 (-0.056, +0.015) | -0.22 | 7 / 10 of 17 | 0.548 (1.000) | 0.432 (1.000) |
| unet_resnet34 | attention_unet_resnet34_tuned | -0.010 (-0.042, +0.022) | -0.14 | 8 / 9 of 17 | 0.678 (1.000) | 0.585 (1.000) |
| unet_resnet34 | transunet_r50_vit_b16_tuned | +0.040 (-0.004, +0.092) | +0.38 | 10 / 7 of 17 | 0.207 (1.000) | 0.151 (1.000) |
| unet_resnet34 | unetr_vit_b16_tuned | -0.008 (-0.034, +0.023) | -0.13 | 6 / 11 of 17 | 0.263 (1.000) | 0.621 (1.000) |
| unet_resnet34 | threshold_zscore | -0.252 (-0.379, -0.130) | -0.92 | 1 / 16 of 17 | 0.002 (0.022) | 0.001 (0.013) |
| unet_efficientnet_b2 | attention_unet_resnet34_tuned | +0.007 (-0.046, +0.060) | +0.06 | 7 / 10 of 17 | 0.890 (1.000) | 0.799 (1.000) |
| unet_efficientnet_b2 | transunet_r50_vit_b16_tuned | +0.057 (+0.011, +0.112) | +0.52 | 10 / 7 of 17 | 0.089 (0.709) | 0.046 (0.411) |
| unet_efficientnet_b2 | unetr_vit_b16_tuned | +0.009 (-0.027, +0.050) | +0.11 | 7 / 10 of 17 | 1.000 (1.000) | 0.701 (1.000) |
| unet_efficientnet_b2 | threshold_zscore | -0.235 (-0.362, -0.124) | -0.91 | 1 / 16 of 17 | 0.002 (0.022) | 0.001 (0.009) |
| attention_unet_resnet34_tuned | transunet_r50_vit_b16_tuned | +0.050 (+0.004, +0.116) | +0.39 | 14 / 3 of 17 | 0.008 (0.071) | 0.052 (0.417) |
| attention_unet_resnet34_tuned | unetr_vit_b16_tuned | +0.002 (-0.032, +0.051) | +0.02 | 5 / 12 of 17 | 0.132 (0.927) | 0.985 (1.000) |
| attention_unet_resnet34_tuned | threshold_zscore | -0.242 (-0.374, -0.102) | -0.82 | 1 / 16 of 17 | 0.002 (0.023) | 0.004 (0.039) |
| transunet_r50_vit_b16_tuned | unetr_vit_b16_tuned | -0.048 (-0.077, -0.018) | -0.75 | 1 / 16 of 17 | 0.002 (0.023) | 0.007 (0.067) |
| transunet_r50_vit_b16_tuned | threshold_zscore | -0.291 (-0.402, -0.199) | -1.31 | 1 / 16 of 17 | 0.000 (0.000) | 0.000 (0.000) |
| unetr_vit_b16_tuned | threshold_zscore | -0.244 (-0.357, -0.143) | -1.04 | 1 / 16 of 17 | 0.001 (0.015) | 0.000 (0.004) |

With few patients the tests have low power: a large p-value is not evidence that two runs are equal.
