# Task 3 — Robustness to brightness changes

This experiment measures whether the Task 2 ResNet50-plus-texture detector remains reliable when image brightness changes. It compares three conditions:

| Condition | Pillow brightness factor |
|---|---:|
| Dim | 0.75 |
| Original reference | 1.00 |
| Bright | 1.25 |

A factor of 1.0 leaves the image unchanged. Each adjustment is applied in memory to the RGB image **before** the existing chip crop and feature-extraction steps, so the experiment includes any effect on localization as well as on the ResNet and texture features. Source images are not modified.

## Evaluation design

The experiment reuses Task 1's frozen primary chip-group and stricter cohort outer folds, Task 2's saved fold-specific inner-search choices, and Task 2's original-image feature cache where available. For each outer fold, the selected Task 2 classifier is trained on the original outer-training images. The same fitted classifier predicts both the original and brightness-adjusted versions of that fold's held-out images. Altered validation images are never used for fitting or model selection.

The script evaluates all 106 held-out images for both split schemes. It reports accuracy, counterfeit precision/recall, F1, balanced accuracy, and confusion matrices. The graph plots accuracy and counterfeit recall for each condition. Comparing both is useful because the dataset contains more authentic than counterfeit images.

Brightness changes are synthetic and do not capture all real-world lighting or camera effects. Interpret results as sensitivity to these chosen transformations, not as a deployment guarantee. This experiment varies brightness only; it does not establish which of several different image conditions has the greatest impact.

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

## Outputs

Results are written under `task3/artifacts/`:

- `metrics.json` — metrics for each split/condition and deltas from original.
- `primary_predictions.csv`, `cohort_predictions.csv` — held-out per-image predictions with labels, fold, group, and brightness condition.
- `task3_brightness_performance.png` — accuracy and counterfeit-recall graph.
- `config.json` — factors, split hashes, and evaluation method.
