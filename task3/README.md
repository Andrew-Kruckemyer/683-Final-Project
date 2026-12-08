# Task 3 — Robustness to brightness changes

## Rerun on the final improved model

This experiment uses Task 2's ResNet50 whole-chip and 3×3 tiled features. The **79.25%** reference comes from the same 106 primary validation images and saved Task 1 inner folds used to reproduce the tiled result. Regularization is selected by balanced accuracy within the saved inner folds.

Each fold model trains on original-brightness images. The experiment evaluates that same model on its held-out photos at the original, dimmed, and brightened settings. Pillow applies brightness before chip localization and feature extraction.

| Brightness | Accuracy | Balanced accuracy | Counterfeit recall | Confusion matrix |
|---|---:|---:|---:|---|
| Original (1.00×) | 79.25% | 80.91% | 86.11% | `[[53, 17], [5, 31]]` |
| Dim (0.10×) | 54.72% | 63.02% | 88.89% | `[[26, 44], [4, 32]]` |
| Bright (2.00×) | 63.21% | 64.72% | 69.44% | `[[42, 28], [11, 25]]` |

Rows in each confusion matrix are actual labels and columns are predicted labels, ordered authentic (0), counterfeit (1).

![Brightness sensitivity of the tiled ResNet50](artifacts/improved/brightness_performance.png)

Dimming produced the larger accuracy drop. False alarms rose from **17 to 44 out of 70 authentic images**. Brightening increased missed counterfeits from **5 to 11 out of 36**. Dimming can reduce chip-to-background contrast, and brightening can obscure detail in highlights. These are possible explanations for the observed changes.

From the repository root, run the following command after installing the project dependencies. [Project setup](../README.md#run)

```bash
python -m task3.improved_brightness
```

The command writes the [metrics](artifacts/improved/metrics.json), [saved fold settings](artifacts/improved/config.json), and [graph](artifacts/improved/brightness_performance.png) to `task3/artifacts/improved/`.

## Earlier texture-model experiment

This experiment measures whether the Task 2 ResNet50-plus-texture detector remains reliable when image brightness changes. It compares three conditions:

| Condition | Pillow brightness factor |
|---|---:|
| Dim | 0.10 |
| Original reference | 1.00 |
| Bright | 2.00 |

A factor of 1.0 leaves the image unchanged. Each adjustment is applied in memory to the RGB image **before** the existing chip crop and feature-extraction steps, so the experiment includes any effect on localization as well as on the ResNet and texture features. Source images are not modified.

### Evaluation design

The experiment reuses Task 1's frozen primary chip-group and stricter cohort outer folds, Task 2's saved fold-specific inner-search choices, and Task 2's original-image feature cache where available. For each outer fold, the selected Task 2 classifier is trained on the original outer-training images. The same fitted classifier predicts both the original and brightness-adjusted versions of that fold's held-out images. Altered validation images are never used for fitting or model selection.

The script evaluates all 106 held-out images for both split schemes. It reports accuracy, counterfeit precision/recall, F1, balanced accuracy, and confusion matrices. The graph plots accuracy and counterfeit recall for each condition. Comparing both is useful because the dataset contains more authentic than counterfeit images.

### Run

From the repository root, install the project's dependencies as described in the [main README](../README.md#run), then run:

```powershell
python -m task3.brightness evaluate
```

To select a device explicitly:

```powershell
python -m task3.brightness evaluate --device cpu
```

The command requires the Task 1 frozen assignments/features and Task 2 evaluation artifacts. If features are missing, the existing Task 2 loader regenerates them; the first feature extraction may download the ResNet50 weights.


### Analysis

The strongest overall degradation on the primary grouped split came from extreme dimming. Accuracy fell from **69.8%** on the original images to **42.5%** at 0.10× brightness, and balanced accuracy dropped from **68.4%** to **48.3%**. The dim condition produced 49 false counterfeit alarms among 70 authentic images, compared with 19 on the original images. Counterfeit recall did not fall in this split (it rose slightly from 63.9% to 66.7%), so the accuracy loss mainly reflects many more false positives.

Extreme brightening also hurt primary-split performance: accuracy was **53.8%**, balanced accuracy **53.5%**, and counterfeit recall **52.8%**. In other words, the bright condition missed 17 of 36 counterfeits, versus 13 on the original images. Dimming therefore had the larger impact on overall primary-split accuracy, while brightening reduced counterfeit recall more.

The stricter cohort results need extra caution. Its original model missed all 36 counterfeits (0% recall). Dimming raised recall to 25.0%, and brightening to 8.3%, but their accuracies were only 51.9% and 47.2%, respectively. These recall increases do not show that either altered condition is reliably detecting counterfeits; performance remains weak and sensitive to the evaluation split.

A likely reason for the changes is that the classifier and its chip-localization/texture pipeline were developed on original-condition images. At 0.10×, darkening can erase visible detail and change chip-to-background contrast, increasing false alarms; at 2.00×, bright pixels can clip and obscure surface detail, contributing to missed counterfeits. These mechanisms are plausible explanations, not separately tested causes. The transformations are synthetic and extreme, so the results measure sensitivity to these brightness factors—not to every real camera or lighting condition.

### Outputs

Results are written under `task3/artifacts/`:

- `metrics.json` — metrics for each split/condition and deltas from original.
- `primary_predictions.csv`, `cohort_predictions.csv` — held-out per-image predictions with labels, fold, group, and brightness condition.
- `task3_brightness_performance.png` — accuracy and counterfeit-recall graph.
- `config.json` — factors, split hashes, and evaluation method.
