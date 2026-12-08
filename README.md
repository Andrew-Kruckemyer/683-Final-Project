# Image-based counterfeit IC detection — frozen-feature screening

A frozen pretrained ResNet50 turns each chip photo into features, and a small logistic-regression head labels it authentic (0) or counterfeit (1). No API service or paid inference is used.

## Overview

| Task | Where | Headline |
|---|---|---|
| 1. Baseline | this README, `detect.py` | ResNet50 global features: 68.87% on 106 grouped held-out images (team protocol) |
| 2. Improvement | [Task 2 below](#task-2--detection-performance-improvement) | Texture improved the baseline to 69.81%. In the tiled experiment, adding tiles raised accuracy from 70.75% to 79.25% using the saved inner folds. |
| 3. Robustness | [`task3/`](task3/README.md) | Tiled model accuracy drops from 79.25% to 54.72% when dimmed and 63.21% when brightened. |
| 4. Failure analysis | [`task4/`](task4/README.md) | 22 held-out errors, photo-condition shortcut check, and whole-chip Grad-CAM |
| Demo | `demo.py`, [`DEMO.md`](DEMO.md) | Classifies a folder, prints accuracy, writes the CSV, saves Grad-CAM heatmaps |

**Data.** The main training and cross-validation runs use the 112-image `Larger IC dataset`. The 11 photos in `unseen_test/` come from the instructor's original dataset and have distinct decoded pixels from the training photos. The team used these photos to compare variants and demonstrate the shipped model. The other 19 photos in the original dataset match larger-set images by decoded-pixel hash.

### Run the final model

Use **Python 3.12** (the pinned `torch==2.8.0` has no wheels for 3.13+). With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Andrew-Kruckemyer/683-Final-Project.git && cd 683-Final-Project
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-lock.txt
python demo.py unseen_test --cam demo_out --output unseen_predictions.csv   # expect 8/11
python demo.py "/path/to/new/images" --output predictions.csv                 # any folder
```

The first run downloads the public ResNet50 weights (~98 MB) into `artifacts/`; after that everything runs offline. `--model task1` or `--model task2` runs the earlier classifiers.

## Repository contents

The repository includes the **112-image larger dataset**, the 11 demo images, source code, dependency files, the fitted classifiers, frozen configuration/split assignments, and recorded metrics/figures. Large pretrained encoder weights, intermediate feature arrays, caches, and generated experiment directories are excluded.

## Task 1 — Baseline

### Quick start

Groupmates can clone the repository and run prediction without retraining the classifier:

```bash
git clone https://github.com/Andrew-Kruckemyer/683-Final-Project.git
cd 683-Final-Project
uv venv --python 3.12 .venv   # or python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python detect.py predict --input "Larger IC dataset" --output predictions.csv
```

The first prediction automatically downloads the public ResNet50 weights (~98 MB). Subsequent predictions work offline. This command predicts the development images with the full-data refit; it does not measure unseen accuracy.

To reproduce training/evaluation, reuse the included frozen assignments and run `detect.py extract` followed by `detect.py train`. **Do not run `prepare` after cloning:** the protocol is already included. Intermediate features and fold models are regenerated locally. `verify.py` checks the full original development run, including smoke fixtures; those additional local fixtures are not included in the repository, so verification is not a fresh-clone setup command.

### Task 1 results

| Evaluation | Held-out n | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Primary: grouped chips/captures, represented families | 106 | **68.87% (73/106)** | 53.66% | 61.11% | 57.14% |
| Stricter: broader source/marking cohorts | 106 | **43.40% (46/106)** | 0.00% | 0.00% | 0.00% |

Counterfeit (1) is positive. Primary confusion matrix, rows=true, columns=predicted, order authentic/counterfeit: `[[51,19],[14,22]]`. Cohort confusion matrix: `[[46,24],[36,0]]`. The stricter evaluation misses every counterfeit image. These results do **not** establish a dependable counterfeit detector.

Always predicting authentic gives 70/106 = 66.04% accuracy and zero counterfeit recall. The primary model beats that accuracy by only three images (2.83 percentage points), while detecting 22 counterfeit images and falsely flagging 19 authentic ones. The higher primary score should not be advertised as supplier-independent accuracy. This Task 1 classifier scores 6/11 on the unseen images in `unseen_test/` (`python demo.py unseen_test --model task1`). Scores from earlier entirely-package-held-out experiments are not directly comparable to this different evaluation target, grouping, encoder and sample count.

![Primary confusion matrix](artifacts/primary_confusion_matrix.png)

### Run

Python 3.12 is required (`torch==2.8.0` has no wheels for Python 3.13+). For a fresh clone:

```bash
uv venv --python 3.12 .venv   # or python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

The complete dependency lock was generated on macOS/arm64; `requirements.txt` lists main pinned packages if a transitive wheel is unavailable on another platform. No API key is required. A first extraction without saved weights downloads the public ~98 MB ResNet50 checkpoint. Saved weights support offline prediction. CPU inference and Mac MPS feature extraction were executed; CUDA is selectable where available.

The frozen audit assignments and protocol are included in this repository. After cloning, skip `prepare` and start with `extract` for a training reproduction. Use `prepare` only for an entirely new experiment directory without an existing protocol:

```bash
# Only for an initial empty artifacts directory:
.venv/bin/python detect.py prepare

# Generate fixed image features (features.npy is not tracked):
.venv/bin/python detect.py extract --device auto

# Refit/evaluate using the saved assignments and inner selection:
.venv/bin/python detect.py train

# Classify any folder recursively:
.venv/bin/python detect.py predict --input "/path/to/images" --output new_predictions.csv
```

Use `--device cpu`, `--device mps`, or `--device cuda` with extraction/prediction if desired. Training uses CPU and saved features. Rerunning `train` overwrites generated models/results; copy the artifacts directory first if preserving a run. `prepare` refuses to overwrite a frozen protocol. The original source images are never edited. The dataset committed here retains the instructor-provided file bytes.

The batch command writes exactly `image_id,predicted_label` (0 authentic, 1 counterfeit). Relative paths preserve repeated basenames in subfolders. Case-insensitive PNG, JPG/JPEG, BMP, TIF/TIFF and WEBP are supported. Non-images are ignored; corrupt supported files raise an error rather than silently losing a prediction. Empty input produces a header-only CSV; multiframe files use the first frame. Only pixel content enters feature extraction. Filenames, labels, source codes, package IDs and paths are used for organization/evaluation, never for classification. EXIF orientation is applied and transparency composited on white.

**The locally generated root `predictions.csv` contains all 112 images classified by the final model refitted on all development data. These are in-sample predictions, not validation accuracy.** True held-out decisions and metrics are in `artifacts/primary_validation_predictions.csv` and `artifacts/cohort_validation_predictions.csv`; those each contain 106 rows. The six excluded-from-evaluation images have no claimed independent score. The final refit has no separate test score.

### Audit and independence

112 PNG images: **70 authentic, 42 counterfeit**. Directory labels define the ground truth and agree with A/C prefixes; no appearance-based relabeling was performed. 111 images are 2560 × 1920; one (`A-D-64QFP-35B-D.png`) is 2465 × 1920. There are 56 inferred filename chip IDs, each with front/back views. This is not proof of 56 independent physical chips. Several numbered photos have matching markings/geometry and look transformed. Camera sessions and suppliers are undocumented.

| Package family | Authentic | Counterfeit |
|---|---:|---:|
| 08DIP | 26 | 14 |
| 16SOIC | 4 | 6 |
| 28SOP | 6 | 4 |
| 48QFP | 0 | 6 |
| 64QFP | 34 | 12 |

Files include blur, strong tint, gray/black backgrounds, glare and a partly framed chip. They were retained with their provided labels. Source codes D/J occur only with authentic labels; E/T only counterfeit; O appears with both. Package, part/lot markings, color, source, magnification and postprocessing may therefore act as shortcuts. The pixels still contain those correlations even though filenames are excluded from the model.

No exact decoded-pixel duplicate pairs were found. All 6,216 pairs were audited using full-image and cropped perceptual hashes; 388 pairs have distance ≤6 in at least one representation. Such flags include common silhouettes/blank backs and are **not proof of duplicate identity**. They are retained in `artifacts/audit/pairwise_similarity.csv`, including whether each pair was grouped together. We do not claim every hash match is a duplicate or every repetition has been found.

Original contact sheets `page_1.jpg`…`page_5.jpg` and corresponding localized crop sheets were reviewed. Before fitting any classifier, the following conservative merges were chosen based on matching printed parts/geometry and suspected transformation relationships:

- A-O 08DIP 21–23: one group.
- A-D 64QFP 24–33: one group.
- C-O 08DIP 36–38/46–48: one group.
- C-T 64QFP 12/40/41: one group; 13/42: another.
- C-T 48QFP 19/20/39: one group.
- Otherwise, keep all views of the inferred filename chip ID together.

This yields **35 primary groups**. These are conservative identity hypotheses, not verified physical-chip annotations. Visually distinct captures can still share manufacturing lots and acquisition effects. Residual dependence may inflate the primary score; broader grouping may also combine genuinely distinct chips and is more conservative. We therefore report a second grouping with **15 source/package/marking cohorts**: collapse A-D ADC 08DIP, A-D Si8902B 16SOIC, A-J 28SOP, C-E Si8902B and C-T 28SOP batches; A-D 64QFP cohorts are SM14–18, D24–33 and D34–35; C-T 64QFP retains the reviewed grouping. Other source/package groups remain together.

**48QFP has only one conservative cohort and only counterfeit examples.** It cannot provide a genuinely new same-family group for validation. Those six images are retained for training in every fold and in the final refit, but never counted as validation successes. Both evaluations cover the same other **106 images: 70 authentic, 36 counterfeit**. No images were excluded because a classifier found them difficult. The lack of an independent 48QFP group prevents estimating that family's performance.

### Evaluation frozen before training

`artifacts/assignments.csv` records every image hash, label, physical-ID hypothesis, primary group, cohort, and both fold assignments. `fold=-1` denotes training-only 48QFP. The protocol/configuration hashes and UTC freeze timestamp are recorded in `artifacts/protocol.json`. The seeded procedure (683) searches label-count-balanced group partitions. It never uses feature vectors or classifier performance to choose splits. All validation families are represented in the respective training portion; groups, suspected transformations and chip views never cross a boundary. This evaluates new grouped captures within represented families rather than demanding transfer to an entirely absent package family.

Each outer training portion is split again into two grouped inner folds. An inner singleton-family group stays training-only rather than becoming an unseen-family validation example. Inner folds contain both classes. Normalization statistics and classifier fitting see only inner training rows. Choose settings using pooled inner accuracy, then balanced accuracy/F1 as tie-breakers; refit on the outer training portion and predict its held-out fold. Saved `inner_assignments.csv`, search scores, training image IDs, and selected settings permit inspection. Outer labels are never used for hyperparameter selection. Each eligible image is scored once per evaluation.

The initial experiment used logistic heads only and is preserved in `artifacts/logistic_initial`: primary accuracy 67.92%, cohort accuracy 43.40%. After observing its limited performance, a bounded SVM-head extension was recorded in the protocol. Both head types are then selected only within each training portion. The extension improves primary accuracy by one image to 68.87%, with no cohort gain. This is a development comparison after seeing initial results, not a fresh independent test. No additional encoders, prompts or outer-score-driven parameter searches were used.

| Evaluation | Fold | n | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| primary | 0 | 36 | 75.00% | 57.14% | 100.00% | 72.73% |
| primary | 1 | 38 | 68.42% | 50.00% | 83.33% | 62.50% |
| primary | 2 | 32 | 62.50% | 0.00% | 0.00% | 0.00% |
| cohort | 0 | 36 | 0.00% | 0.00% | 0.00% | 0.00% |
| cohort | 1 | 34 | 64.71% | 0.00% | 0.00% | 0.00% |
| cohort | 2 | 36 | 66.67% | 0.00% | 0.00% | 0.00% |

Fold means and sample standard deviations are included in `metrics.json`. They are descriptive variability, not confidence intervals; related photos and uncertain chip identity violate independent-image assumptions. The final classifier is selected using inner grouped CV on all development data and refitted on all 112 images. Its selection score is not an additional independent accuracy measurement.

### Method

The [public Torchvision ResNet50 ImageNet1K V2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) is used as a **fixed feature extractor**. It converts image appearance into numerical features. A small logistic/linear-SVM/RBF-SVM classifier learns how those features associate with supplied authenticity labels. No large vision network is trained or fine-tuned on the small dataset.

1. Load RGB pixels and localize the chip by contrast with median border color on a maximum-640-pixel thumbnail (RGB distance >30). Close/fill the mask, find its largest component, add a 12% margin, and map the crop to original pixels. Use full image if no adequate component exists. This handles pale, gray and dark backgrounds, but cannot repair missing or blurred source content.
2. Pad without stretching and resize to 448 × 448 with bicubic interpolation. Normalize with ImageNet RGB mean/std. This intentionally retains more detail than the default 224-pixel classification transform, though fine microtexture is still lost.
3. Extract spatial mean and standard deviation of the final 2,048-channel feature map: 4,096 fixed features.
4. Inside training-only inner folds, compare logistic C `[.001,.01,.1,1,10]` and linear/RBF SVM C `[.1,1,10]`, standard scaling or per-image unit normalization, balanced or unweighted classes. RBF gamma is `scale`. There are 44 total configurations in the saved extended protocol. Encoder and localization are not selected using outer results.
5. Fit the selected head and predict a binary label. Saved sigmoid-encoded SVM margins, when applicable, are **not calibrated probabilities**. The threshold is fixed; no outer threshold tuning is performed.

The primary result has better counterfeit recall than an always-authentic rule, but false positives remain high (19/70), and fourteen counterfeits are missed. Cohort performance collapses, consistent with dependence on collection-specific cues; that is evidence of a generalization limit, not proof of which visual feature causes it. Better representative, independently authenticated specimens and shared acquisition conditions would be needed for a stronger deployment claim.

### Verification and files

The actual batch command was run on all 112 development images. A separate four-image smoke folder includes repeated identical content under misleading names, duplicate basenames in nested folders, PNG/JPEG mixed-case extensions and a text file. The CSV must contain exactly one row per supported image. These are engineering checks, not new accuracy tests.

```bash
.venv/bin/python verify.py
```

Verification checks unchanged image hashes; group/chip/cohort isolation; represented validation families; training-only scaling; selected settings reconstructed from inner scores; no outer images in inner folds; saved fold predictions/metrics; no training-only images scored; and batch outputs matching cached-feature inference. Saved weights are checked against the official filename hash on download; full weight/feature/config hashes are in provenance. The encoder and classifier run offline after download.

- `detect.py`: audit/split, feature extraction, nested evaluation and batch CLI.
- `requirements.txt`, `requirements-lock.txt`: reproducible environment.
- `artifacts/config.json`, `protocol.json`, `assignments.csv`, `inner_assignments.csv`: fixed methodology and all splits.
- `artifacts/audit/`: metadata, all-pairs similarity audit, original and cropped contact sheets, summary.
- `artifacts/resnet50-11ad3fa6.pth`, `classifier.joblib`: complete inference weights.
- `artifacts/features.npy`, `features_metadata.json`: fixed features and integrity/row-order metadata.
- `artifacts/primary_*` and `cohort_*`: fold models/searches, held-out predictions and labeled confusion matrices.
- `artifacts/metrics.json`, `final_selection.json`, `provenance.json`: actual results and model-selection provenance.
- `artifacts/logistic_initial/`: initial logistic result, protocol/config/source and full-data model.
- Root `predictions.csv`: all 112 final-refit outputs, explicitly in-sample.
- `artifacts/verification.json`, `smoke/`: machine-readable verification and batch checks.

The Task 1 baseline and verification runs were completed locally.

## Task 2 — Detection performance improvement

### Texture and background masking

We tested high-resolution texture features, background masking, and the combination on the same 106 validation images and saved folds used in Task 1.

Adding texture features raised primary accuracy from **68.87% to 69.81%** by catching one additional counterfeit. Masking alone scored **59.43%** and masking with texture scored **65.09%**. Every variant scored **43.40%** on the stricter split and missed all 36 counterfeit images.

![Accuracy and counterfeit recall for the Task 1 baseline and the texture and masking variants](task2/task2_performance_comparison.png)

See the full metrics, interpretation, and run commands in the [texture and masking README](task2/README.md).

### Whole-chip and tiled features

The extension used nine overlapping tiles to give the encoder a closer view of the chip. It tested ResNet50 and ConvNeXt features from the whole chip, tiles, and combinations of both. The two rows below compare ResNet50 with the same logistic regression classifier and the same 106 primary validation images.

| Inner folds used to tune regularization | Whole-chip features | Whole-chip + tiled features |
|---|---:|---:|
| Saved Task 1 inner folds | 70.75% (75/106) | **79.25% (84/106)** |
| Earlier rerun with three generated inner folds | 70.75% (75/106) | 67.92% (72/106) |

The extension now defaults to the saved inner folds. Run `python -m improve.evaluate evaluate --resnet-only` to reproduce the ResNet50 comparison, including **79.25%** for the whole-chip + tiles model. Without `--resnet-only`, the same evaluation also runs the ConvNeXt variants. [Detailed extension results](improve/README.md)

### Live demo

The default model in `demo.py` combines whole-chip and tiled ResNet50 features. On the 11 demo images, both the shipped tiled model and the texture model scored **8/11**. The tiled model caught **3 of 5** counterfeits and the texture model caught **4 of 5**. Use `--model task2` to run the texture model. Both are available through the quick-start commands above. [Live demo runbook](DEMO.md)

## Task 3 — Robustness and Sensitivity Analysis

The brightness experiment starts from the Task 2 **whole-chip + tiled ResNet50** result of **79.25% (84/106)**. It reuses the saved inner folds to select each fold model and applies brightness changes only to its held-out images.

| Brightness | Accuracy | Counterfeit recall |
|---|---:|---:|
| Original (1.00×) | 79.25% | 86.11% |
| Dim (0.10×) | 54.72% | 88.89% |
| Bright (2.00×) | 63.21% | 69.44% |

![Accuracy and counterfeit recall at three brightness levels for the tiled ResNet50](task3/artifacts/improved/brightness_performance.png)

Dimming produced the larger accuracy drop. False alarms rose from **17 to 44 out of 70 authentic images**. Brightening increased missed counterfeits from **5 to 11 out of 36**. These changes can affect both chip localization and the visible surface detail.

Run the tiled-model experiment with `python -m task3.improved_brightness`. The detailed README also includes the earlier texture-model experiment. [Task 3 methods, metrics, and commands](task3/README.md)

## Task 4 — Failure analysis and security implications

The tiled model made **22 errors** on the same saved primary folds used for Tasks 2 and 3. The analysis includes false positives, false negatives, whole-chip Grad-CAM, and a check of how much basic photo statistics can predict. Run `python -m task4.failure_analysis`. [Failure analysis and figures](task4/README.md)
