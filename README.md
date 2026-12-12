# Image-based counterfeit IC detection

The classifier labels IC photos as authentic (0) or counterfeit (1). Task 1 uses a frozen ResNet50 to describe the whole chip. Task 2 adds closer views from overlapping tiles. Both use a class-balanced logistic regression classifier.

## Overview

| Task | Result |
|---|---|
| 1. Baseline | Whole-chip ResNet50 scored **70.75% (75/106)** on the primary grouped validation photos. |
| 2. Improvement | Whole-chip + tiled ResNet50 scored **79.25% (84/106)** on the same photos. |
| 3. Robustness | Tiled-model accuracy fell to **54.72%** when dimmed and **63.21%** when brightened. |
| 4. Failure analysis | The tiled model made **22 errors**. The failure analysis compares misclassified images with similar training photos and checks how much simple photo conditions can predict. |

## Run

From the repository root, use Python 3.12 and install the pinned dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt

# Task 1 whole-chip baseline
python demo.py "/path/to/images" --model task1 --output task1_predictions.csv

# Task 2 whole chip + tiles
python demo.py "/path/to/images" --model task2 --output predictions.csv
```

The first run downloads the public ResNet50 weights. Subsequent inference can run offline. The command accepts one image or a folder, searches folders recursively, and writes `image_id,predicted_label`. For folders, `image_id` is the relative path within the input folder. The classifier uses image pixels. With `--cam`, the demo also saves whole-chip Grad-CAM heatmaps. [Live demo runbook](DEMO.md)

[Final model classifications for the 11 demo photos](improve/results/task2_demo_predictions.csv)

## Data and evaluation

The instructor's larger development dataset contains **112 photos** across five package families (70 authentic, 42 counterfeit). Class labels come from the `Authentic` and `Counterfeit` folders. The audit identified 56 apparent chip IDs and grouped known views and suspected near-duplicate captures into 35 primary groups. Chip identity and physical lot membership were inferred from the supplied photos and labels. Background, lighting, and printed markings can correlate with class.

Both models use the same three saved primary outer folds. A chip group stays in one fold. Each fold uses two saved inner folds to select logistic regression regularization by balanced accuracy, and then predicts on the outer held-out photos. The six photos of the lone 48QFP group are training-only, leaving **106 scored photos** (70 authentic, 36 counterfeit). [Image and outer-fold assignments](artifacts/assignments.csv) · [Inner-fold assignments](artifacts/inner_assignments.csv)

The 11 demo photos have distinct decoded pixels from the development images. The team used them to compare variants, and some printed lot markings are shared with development photos. The professor's blind evaluation uses a separate set.

## Task 1 — Whole-chip baseline

The pipeline finds the chip by contrast with the image border, crops it, and pads and resizes the crop to 448 × 448. The frozen ResNet50 summarizes each channel of its final feature map by its mean and standard deviation. That gives 4,096 features. Standard scaling and class-balanced logistic regression fit on the training photos in each fold.

| Scored images | Accuracy | Balanced accuracy | Counterfeit precision | Counterfeit recall | Counterfeit F1 |
|---:|---:|---:|---:|---:|---:|
| 106 | **70.75% (75/106)** | 73.81% | 54.55% | 83.33% | 65.93% |

![Task 1 whole-chip baseline confusion matrix](improve/results/task1/confusion_matrix.png)

The baseline caught **30 of 36 counterfeits** and falsely flagged **25 of 70 authentic photos**. Always guessing authentic scores 66.04% on these folds and catches zero counterfeits.

Run `python detect.py train` or `python -m improve.baseline` to reproduce the evaluation and refit on all 112 development photos. The batch command `python detect.py predict --input "/path/to/images"` uses the same checkpoint as `python demo.py --model task1 "/path/to/images"`. [Checkpoint](improve/results/task1/classifier.joblib) · [Metrics](improve/results/task1/metrics.json) · [Fold settings](improve/results/task1/config.json) · [Validation predictions](improve/results/task1/validation_predictions.csv)

## Task 2 — Adding tiled views

The improved model divides the chip crop into a 3×3 grid of overlapping tiles and resizes each tile to 448 × 448. It averages the ResNet50 tile embeddings and adds them to the whole-chip embedding. The evaluation uses the same images, folds, classifier, and tuning procedure as Task 1.

| Feature set | Primary accuracy | Counterfeit recall | False alarms | Missed counterfeits |
|---|---:|---:|---:|---:|
| Task 1 whole chip | 70.75% (75/106) | 83.33% | 25 | 6 |
| Tiles only | 81.13% (86/106) | 91.67% | 17 | 3 |
| **Task 2 whole chip + tiles** | **79.25% (84/106)** | **86.11%** | **17** | **5** |

![Accuracy for whole chip, 3×3 tiles only, and whole chip plus tiles](improve/results/saved_folds_resnet/comparison.png)

Adding tiles to the whole chip got **nine more photos right**, with eight fewer false alarms and one fewer missed counterfeit. Tiles alone scored highest on the primary folds and correctly classified 7 of 11 demo photos in the comparison. Whole chip + tiles scored **8/11** in the demo, matching the Task 1 baseline. The shipped Task 2 model caught **3 of 5** demo counterfeits. Task 1 caught **4 of 5**.

In a separate check that held out broader source and marking groups, whole chip scored **20.75%** and whole chip + tiles scored **18.87%**. The primary improvement applies to the primary grouped evaluation. Use `--split cohort` to reproduce the stricter check.

Run `python -m improve.evaluate evaluate --resnet-only` for the matched Task 1 and Task 2 comparison. [Detailed comparison, graph, and model refit instructions](improve/README.md)

## Task 3 — Robustness and Sensitivity Analysis

The brightness experiment starts from the Task 2 **whole-chip + tiled ResNet50** result of **79.25% (84/106)**. It reuses the saved inner folds to select each fold model and applies brightness changes only to its held-out images.

| Brightness | Accuracy | Counterfeit recall |
|---|---:|---:|
| Original (1.00×) | 79.25% | 86.11% |
| Dim (0.10×) | 54.72% | 88.89% |
| Bright (2.00×) | 63.21% | 69.44% |

![Accuracy and counterfeit recall at three brightness levels for the tiled ResNet50](task3/artifacts/improved/brightness_performance.png)

Dimming produced the larger accuracy drop. False alarms rose from **17 to 44 out of 70 authentic images**. Brightening increased missed counterfeits from **5 to 11 out of 36**. These changes can affect both chip localization and the visible surface detail.

Run the tiled-model experiment with `python -m task3.improved_brightness`. [Task 3 methods, metrics, and commands](task3/README.md)

## Task 4 — Failure analysis and security implications

The tiled model made **22 errors** on the same saved primary folds used for Tasks 2 and 3. The analysis includes false positives, false negatives, whole-chip Grad-CAM, and a check of how much basic photo statistics can predict. Run `python -m task4.failure_analysis`. [Failure analysis and figures](task4/README.md)
