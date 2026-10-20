| Run | Dice | ΔDice (95% CI) | Tumor-slice Dice | ΔTumor-slice Dice (95% CI) | Detection | Empty FP | Verdict (Dice) |
|---|---|---|---|---|---|---|---|
| unet_resnet34 | 0.887 | baseline | 0.785 | baseline | 96.6% | 0.9% | – |
| unet_efficientnet_b2 | 0.901 | +0.014 (-0.007, +0.030) | 0.769 | -0.016 (-0.051, +0.012) | 95.4% | 1.1% | within noise |
| unet_resnet34_tta | 0.895 | +0.008 (-0.000, +0.014) | 0.791 | +0.007 (+0.000, +0.014) | 96.4% | 1.4% | within noise |
| ensemble_r34_b2_tta | 0.905 | +0.018 (+0.003, +0.028) | 0.791 | +0.007 (-0.009, +0.023) | 96.4% | 1.1% | better |
