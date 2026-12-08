# Task 3 — Robustness to brightness changes

This experiment measures whether the Task 2 ResNet50-plus-texture detector remains reliable when image brightness changes. It compares three conditions:

| Condition | Pillow brightness factor |
|---|---:|
| Dim | 0.10 |
| Original reference | 1.00 |
| Bright | 2.00 |

A factor of 1.0 leaves the image unchanged. Each adjustment is applied in memory to the RGB image **before** the existing chip crop and feature-extraction steps, so the experiment includes any effect on localization as well as on the ResNet and texture features. Source images are not modified.

## Evaluation design

The experiment reuses Task 1's frozen primary chip-group and stricter cohort outer folds, Task 2's saved fold-specific inner-search choices, and Task 2's original-image feature cache where available. For each outer fold, the selected Task 2 classifier is trained on the original outer-training images. The same fitted classifier predicts both the original and brightness-adjusted versions of that fold's held-out images. Altered validation images are never used for fitting or model selection.

The script evaluates all 106 held-out images for both split schemes. It reports accuracy, counterfeit precision/recall, F1, balanced accuracy, and confusion matrices. The graph plots accuracy and counterfeit recall for each condition. Comparing both is useful because the dataset contains more authentic than counterfeit images.

## Run

From the repository root, install the project's dependencies as described in the [main README](../README.md#run), then run:

```powershell
python -m task3.brightness evaluate
```

To select a device explicitly:

```powershell
python -m task3.brightness evaluate --device cpu
```

The command requires the Task 1 frozen assignments/features and Task 2 evaluation artifacts. If features are missing, the existing Task 2 loader regenerates them; the first feature extraction may download the ResNet50 weights.


## Analysis

The strongest overall degradation on the primary grouped split came from extreme dimming. Accuracy fell from **69.8%** on the original images to **42.5%** at 0.10× brightness, and balanced accuracy dropped from **68.4%** to **48.3%**. The dim condition produced 49 false counterfeit alarms among 70 authentic images, compared with 19 on the original images. Counterfeit recall did not fall in this split (it rose slightly from 63.9% to 66.7%), so the accuracy loss mainly reflects many more false positives.

Extreme brightening also hurt primary-split performance: accuracy was **53.8%**, balanced accuracy **53.5%**, and counterfeit recall **52.8%**. In other words, the bright condition missed 17 of 36 counterfeits, versus 13 on the original images. Dimming therefore had the larger impact on overall primary-split accuracy, while brightening reduced counterfeit recall more.

The stricter cohort results need extra caution. Its original model missed all 36 counterfeits (0% recall). Dimming raised recall to 25.0%, and brightening to 8.3%, but their accuracies were only 51.9% and 47.2%, respectively. These recall increases do not show that either altered condition is reliably detecting counterfeits; performance remains weak and sensitive to the evaluation split.

A likely reason for the changes is that the classifier and its chip-localization/texture pipeline were developed on original-condition images. At 0.10×, darkening can erase visible detail and change chip-to-background contrast, increasing false alarms; at 2.00×, bright pixels can clip and obscure surface detail, contributing to missed counterfeits. These mechanisms are plausible explanations, not separately tested causes. The transformations are synthetic and extreme, so the results measure sensitivity to these brightness factors—not to every real camera or lighting condition.

## Outputs

Results are written under `task3/artifacts/`:

- `metrics.json` — metrics for each split/condition and deltas from original.
- `primary_predictions.csv`, `cohort_predictions.csv` — held-out per-image predictions with labels, fold, group, and brightness condition.
- `task3_brightness_performance.png` — accuracy and counterfeit-recall graph.
- `config.json` — factors, split hashes, and evaluation method.



## Rerun on the final improved model

`python -m task3.improved_brightness` repeats the same experiment (same primary folds, fold models trained on original images only) for the final ResNet50 global + 3x3 tiles model. Results are in `task3/artifacts/improved/metrics.json`.

| Condition | Accuracy | Balanced acc. | Counterfeit recall | Confusion |
|---|---:|---:|---:|---|
| Dim (0.10x) | 53.8% | 62.3% | 88.9% | [[25,45],[4,32]] |
| Original (1.00x) | 79.2% | 80.9% | 86.1% | [[53,17],[5,31]] |
| Bright (2.00x) | 63.2% | 64.0% | 66.7% | [[43,27],[12,24]] |

The improved model fails the same way: dimming nearly triples false alarms (17 to 45 of 70 authentic chips), and brightening washes out detail so it misses 12 of 36 counterfeits instead of 5. Better clean-image accuracy did not buy robustness to lighting.
