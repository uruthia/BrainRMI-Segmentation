| Run | Dice | ΔDice (95% CI) | Tumor-slice Dice | ΔTumor-slice Dice (95% CI) | Detection | Empty FP | Verdict (Dice) |
|---|---|---|---|---|---|---|---|
| unet_resnet34 | 0.887 | baseline | 0.785 | baseline | 96.6% | 0.9% | – |
| unet_efficientnet_b2 | 0.901 | +0.014 (-0.007, +0.030) | 0.769 | -0.016 (-0.051, +0.012) | 95.4% | 1.1% | within noise |
| attention_unet_resnet34_tuned | 0.869 | -0.018 (-0.066, +0.013) | 0.777 | -0.008 (-0.039, +0.018) | 95.6% | 2.3% | within noise |
| transunet_r50_vit_b16_tuned | 0.890 | +0.003 (-0.040, +0.036) | 0.805 | +0.021 (-0.014, +0.059) | 96.9% | 2.0% | within noise |
| unetr_vit_b16_tuned | 0.873 | -0.014 (-0.039, +0.007) | 0.766 | -0.018 (-0.041, +0.004) | 96.4% | 2.6% | within noise |
| threshold_zscore | 0.517 | -0.370 (-0.495, -0.291) | 0.518 | -0.266 (-0.370, -0.177) | 72.1% | 29.1% | worse |
