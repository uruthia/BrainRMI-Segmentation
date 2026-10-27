## dice per patient (17 patients, 5 runs)

Friedman over all runs: chi2 = 10.96, p = 0.027

Nemenyi post-hoc: average ranks over 17 patients (1 = best), critical difference CD = 1.48 (alpha = 0.05). Runs farther apart than CD differ significantly.

| Run | Average rank |
|---|---|
| transunet_r50_vit_b16_tuned | 2.41 |
| unet_efficientnet_b2 | 2.59 |
| unet_resnet34 | 2.71 |
| attention_unet_resnet34_tuned | 3.35 |
| unetr_vit_b16_tuned | 3.94 |

Groups with no significant difference inside: transunet_r50_vit_b16_tuned, unet_efficientnet_b2, unet_resnet34, attention_unet_resnet34_tuned; unet_efficientnet_b2, unet_resnet34, attention_unet_resnet34_tuned, unetr_vit_b16_tuned

### baseline (difference B - A, Holm over 4 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.002 (-0.034, +0.026) | -0.03 | 8 / 9 of 17 | 0.890 (0.917) | 0.879 (1.000) |
| unet_resnet34 | attention_unet_resnet34_tuned | -0.018 (-0.048, +0.010) | -0.28 | 6 / 11 of 17 | 0.284 (0.852) | 0.286 (1.000) |
| unet_resnet34 | transunet_r50_vit_b16_tuned | +0.026 (-0.012, +0.076) | +0.26 | 9 / 8 of 17 | 0.459 (0.917) | 0.350 (1.000) |
| unet_resnet34 | unetr_vit_b16_tuned | -0.012 (-0.036, +0.017) | -0.21 | 6 / 11 of 17 | 0.159 (0.638) | 0.420 (1.000) |

### all pairs (difference B - A, Holm over 10 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.002 (-0.034, +0.026) | -0.03 | 8 / 9 of 17 | 0.890 (1.000) | 0.879 (1.000) |
| unet_resnet34 | attention_unet_resnet34_tuned | -0.018 (-0.048, +0.010) | -0.28 | 6 / 11 of 17 | 0.284 (1.000) | 0.286 (1.000) |
| unet_resnet34 | transunet_r50_vit_b16_tuned | +0.026 (-0.012, +0.076) | +0.26 | 9 / 8 of 17 | 0.459 (1.000) | 0.350 (1.000) |
| unet_resnet34 | unetr_vit_b16_tuned | -0.012 (-0.036, +0.017) | -0.21 | 6 / 11 of 17 | 0.159 (1.000) | 0.420 (1.000) |
| unet_efficientnet_b2 | attention_unet_resnet34_tuned | -0.016 (-0.070, +0.039) | -0.13 | 6 / 11 of 17 | 0.329 (1.000) | 0.573 (1.000) |
| unet_efficientnet_b2 | transunet_r50_vit_b16_tuned | +0.028 (-0.010, +0.077) | +0.29 | 8 / 9 of 17 | 0.517 (1.000) | 0.309 (1.000) |
| unet_efficientnet_b2 | unetr_vit_b16_tuned | -0.010 (-0.035, +0.026) | -0.15 | 4 / 13 of 17 | 0.045 (0.358) | 0.646 (1.000) |
| attention_unet_resnet34_tuned | transunet_r50_vit_b16_tuned | +0.044 (+0.003, +0.111) | +0.33 | 12 / 5 of 17 | 0.035 (0.313) | 0.053 (0.475) |
| attention_unet_resnet34_tuned | unetr_vit_b16_tuned | +0.006 (-0.030, +0.055) | +0.06 | 6 / 11 of 17 | 0.263 (1.000) | 0.911 (1.000) |
| transunet_r50_vit_b16_tuned | unetr_vit_b16_tuned | -0.038 (-0.063, -0.018) | -0.75 | 2 / 15 of 17 | 0.001 (0.011) | 0.001 (0.009) |

## tumor_dice per patient (17 patients, 5 runs)

Friedman over all runs: chi2 = 11.91, p = 0.018

Nemenyi post-hoc: average ranks over 17 patients (1 = best), critical difference CD = 1.48 (alpha = 0.05). Runs farther apart than CD differ significantly.

| Run | Average rank |
|---|---|
| transunet_r50_vit_b16_tuned | 2.06 |
| unet_resnet34 | 2.82 |
| unet_efficientnet_b2 | 3.00 |
| attention_unet_resnet34_tuned | 3.24 |
| unetr_vit_b16_tuned | 3.88 |

Groups with no significant difference inside: transunet_r50_vit_b16_tuned, unet_resnet34, unet_efficientnet_b2, attention_unet_resnet34_tuned; unet_resnet34, unet_efficientnet_b2, attention_unet_resnet34_tuned, unetr_vit_b16_tuned

### baseline (difference B - A, Holm over 4 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.017 (-0.056, +0.015) | -0.22 | 7 / 10 of 17 | 0.548 (1.000) | 0.432 (1.000) |
| unet_resnet34 | attention_unet_resnet34_tuned | -0.010 (-0.042, +0.022) | -0.14 | 8 / 9 of 17 | 0.678 (1.000) | 0.585 (1.000) |
| unet_resnet34 | transunet_r50_vit_b16_tuned | +0.040 (-0.004, +0.092) | +0.38 | 10 / 7 of 17 | 0.207 (0.828) | 0.151 (0.603) |
| unet_resnet34 | unetr_vit_b16_tuned | -0.008 (-0.034, +0.023) | -0.13 | 6 / 11 of 17 | 0.263 (0.828) | 0.621 (1.000) |

### all pairs (difference B - A, Holm over 10 tests)

| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|
| unet_resnet34 | unet_efficientnet_b2 | -0.017 (-0.056, +0.015) | -0.22 | 7 / 10 of 17 | 0.548 (1.000) | 0.432 (1.000) |
| unet_resnet34 | attention_unet_resnet34_tuned | -0.010 (-0.042, +0.022) | -0.14 | 8 / 9 of 17 | 0.678 (1.000) | 0.585 (1.000) |
| unet_resnet34 | transunet_r50_vit_b16_tuned | +0.040 (-0.004, +0.092) | +0.38 | 10 / 7 of 17 | 0.207 (1.000) | 0.151 (1.000) |
| unet_resnet34 | unetr_vit_b16_tuned | -0.008 (-0.034, +0.023) | -0.13 | 6 / 11 of 17 | 0.263 (1.000) | 0.621 (1.000) |
| unet_efficientnet_b2 | attention_unet_resnet34_tuned | +0.007 (-0.046, +0.060) | +0.06 | 7 / 10 of 17 | 0.890 (1.000) | 0.799 (1.000) |
| unet_efficientnet_b2 | transunet_r50_vit_b16_tuned | +0.057 (+0.011, +0.112) | +0.52 | 10 / 7 of 17 | 0.089 (0.709) | 0.046 (0.411) |
| unet_efficientnet_b2 | unetr_vit_b16_tuned | +0.009 (-0.027, +0.050) | +0.11 | 7 / 10 of 17 | 1.000 (1.000) | 0.701 (1.000) |
| attention_unet_resnet34_tuned | transunet_r50_vit_b16_tuned | +0.050 (+0.004, +0.116) | +0.39 | 14 / 3 of 17 | 0.008 (0.071) | 0.052 (0.417) |
| attention_unet_resnet34_tuned | unetr_vit_b16_tuned | +0.002 (-0.032, +0.051) | +0.02 | 5 / 12 of 17 | 0.132 (0.927) | 0.985 (1.000) |
| transunet_r50_vit_b16_tuned | unetr_vit_b16_tuned | -0.048 (-0.077, -0.018) | -0.75 | 1 / 16 of 17 | 0.002 (0.021) | 0.007 (0.067) |

With few patients the tests have low power: a large p-value is not evidence that two runs are equal.
