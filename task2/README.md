# Earlier texture and masking experiments

The current Task 1 baseline and Task 2 tiled improvement share a logistic regression tuning protocol. The results on this page belong to the earlier classifier search. [Current Task 1 and Task 2 results](../README.md#task-1--whole-chip-baseline)

Adding texture features improved primary grouped validation from **68.87% to 69.81%**, or one additional correct prediction out of 106. The improvement came from a single counterfeit front-view image in one held-out chip group. All other primary predictions stayed the same. On the stricter source/marking-cohort evaluation, all predictions stayed the same at **43.40% accuracy** with zero counterfeit recall.

| Validation split | Model | Correct / total | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| Primary grouped chips/captures | Earlier whole-chip classifier | 73 / 106 | 68.87% | 53.66% | 61.11% | 57.14% |
| Primary grouped chips/captures | Task 2 ResNet50 + texture | 74 / 106 | **69.81%** | **54.76%** | **63.89%** | **58.97%** |
| Stricter source/marking cohorts | Earlier whole-chip classifier | 46 / 106 | 43.40% | 0.00% | 0.00% | 0.00% |
| Stricter source/marking cohorts | Task 2 ResNet50 + texture | 46 / 106 | 43.40% | 0.00% | 0.00% | 0.00% |

Counterfeit (1) is the positive class. Each confusion matrix has true labels as rows and predicted labels as columns, ordered authentic (0), counterfeit (1).

| Validation split | Task 1 matrix | Task 2 matrix |
|---|---|---|
| Primary grouped chips/captures | `[[51, 19], [14, 22]]` | `[[51, 19], [13, 23]]` |
| Stricter source/marking cohorts | `[[46, 24], [36, 0]]` | `[[46, 24], [36, 0]]` |

Task 2 primary fold accuracies were 75.00%, 71.05%, and 62.50% (sample standard deviation 6.39 percentage points). The corresponding cohort fold accuracies were 0.00%, 64.71%, and 66.67% (sample standard deviation 37.94 points). A one-image improvement within the collection gives limited evidence of a general gain. Texture descriptors can respond to glare, blur, and imaging conditions as well as package finish. This comparison does not establish which cues drove the model's decision on the corrected image. Both splits use inferred groups, and there is no independent instructor test score.

## Model and evaluation

Task 2 keeps the 4,096 Task 1 ResNet50 features. In the same chip crop, it samples nine interior patches up to 256 × 256 native pixels each, converts them to grayscale, and measures local brightness patterns and dominant edge directions at multiple scales. Averaging each histogram across patches adds 48 features per image. These features preserve detail that can otherwise be lost when resizing the whole crop. The crop is estimated from pixel contrast and may include surrounding background.

The saved Task 1 outer **and inner** splits are reused. Each scheme evaluates the same 106 images (70 authentic and 36 counterfeit), with the six singleton-family 48QFP images included in training only. Task 2 uses the Task 1 logistic regression and SVM search grid and three relative texture weights (0.25, 0.50, and 1.0). ResNet and texture features are scaled independently so the difference in feature count does not force one block to dominate. All fitted scaling and classifier selection take place inside each outer training portion. Selection uses inner-fold accuracy, then balanced accuracy and F1 to break ties. Image pixels are the only input to feature extraction.

## Background masking experiment

We tested replacing the pixels outside the estimated chip silhouette with solid gray before passing the crop to ResNet50. The mask used the largest connected region from the existing contrast-based crop. The combined variant added the same unmasked texture features as the original Task 2 model. Both variants reused the saved inner and outer folds and scored the same 106 images per split.

| Model | Primary accuracy | Primary precision | Primary recall | Primary F1 | Stricter accuracy | Stricter recall |
|---|---:|---:|---:|---:|---:|---:|
| ResNet50 + texture | 69.81% | 54.76% | 63.89% | 58.97% | 43.40% | 0.00% |
| ResNet50 + masking | 59.43% | 42.22% | 52.78% | 46.91% | 43.40% | 0.00% |
| ResNet50 + masking + texture | 65.09% | 48.72% | 52.78% | 50.67% | 43.40% | 0.00% |

Masking alone introduced 11 new errors on the primary split. Adding texture to the masked model cut that to five. Both masked variants produced the same predictions as the texture model on the stricter split, where they missed all 36 counterfeits. We selected the texture-only improvement for the project.

## Reproduce evaluation and run prediction

The archived whole-chip classifier can be reproduced with `python detect.py legacy-train` and run with `python detect.py predict --legacy --input "/path/to/images"`.

From the repository root, use Python 3.12 and the dependencies in [the project setup](../README.md#run). The evaluation uses the Task 1 ResNet feature cache if its hash matches the saved metadata. Otherwise, it computes the features from the bundled dataset and the public ResNet50 weights. The weights download on first use if absent. Use `--device cpu` to force CPU inference.

```bash
.venv/bin/python -m task2.texture evaluate
.venv/bin/python -m task2.texture predict --input "/path/to/images" --output texture_predictions.csv
```

The prediction command uses the Task 2 classifier refitted on all development images. It writes `image_id,predicted_label` with paths relative to the input folder and one prediction per supported image. See the [Task 1 README](../README.md#run) for the supported image formats. The refit’s tuning score is separate from the held-out accuracy reported above.

The [run configuration](artifacts/config.json), [metrics and paired error counts](artifacts/metrics.json), and per-image results for the [primary](artifacts/primary_validation_predictions.csv) and [cohort](artifacts/cohort_validation_predictions.csv) splits are included with the [fitted classifier](artifacts/classifier.joblib). Demo predictions for the earlier texture classifier are available with `python demo.py unseen_test --model texture`.
