# Task 2 — Tiled features

The extension splits the chip crop into nine overlapping tiles and resizes each to 448 pixels. ResNet50 or ConvNeXt-Small embeds the whole crop, the tiles, or both. The tile feature vectors are averaged. A class-balanced logistic classifier uses the resulting features.

## Reproduced on the saved folds

All variants use the same Task 1 primary outer folds and **106 held-out images**. Within each outer training set, the two saved Task 1 inner folds select logistic regression's regularization by balanced accuracy. Tasks 3 and 4 use this same evaluation setup for the tiled model.

| Feature set | Accuracy | Balanced accuracy | Precision | Recall | F1 | Confusion matrix | Demo refit |
|---|---:|---:|---:|---:|---:|---|---:|
| ResNet50 whole chip (Task 1) | 70.75% | 73.81% | 54.55% | 83.33% | 65.93% | `[[45, 25], [6, 30]]` | 8/11 |
| ResNet50 whole chip + texture | 71.70% | 74.52% | 55.56% | 83.33% | 66.67% | `[[46, 24], [6, 30]]` | 8/11 |
| ResNet50 tiles only | 81.13% | 83.69% | 66.00% | 91.67% | 76.74% | `[[53, 17], [3, 33]]` | 7/11 |
| ResNet50 whole chip + tiles (Task 2) | 79.25% | 80.91% | 64.58% | 86.11% | 73.81% | `[[53, 17], [5, 31]]` | 8/11 |
| ResNet50 whole chip + tiles + texture | 79.25% | 80.91% | 64.58% | 86.11% | 73.81% | `[[53, 17], [5, 31]]` | 8/11 |

Confusion matrix rows are true labels and columns are predictions, ordered authentic (0), counterfeit (1). The demo column uses a separate refit on all 112 development images. The 11 demo photos are held out from that refit and were used to compare model variants. The professor's blind test is separate.

![Accuracy by feature set under the saved-fold protocol](results/saved_folds_resnet/comparison.png)

Adding tiles to the whole-chip features raised primary accuracy from **70.75% to 79.25%**. It reduced false alarms from 25 to 17 and caught one additional counterfeit. Tiles alone had the highest primary accuracy (**81.13%**) and got 7 of 11 demo photos right. Adding texture to the whole-chip-plus-tiles features left the aggregate validation metrics unchanged.

The shipped whole-chip-plus-tiles checkpoint scores **8/11** and catches **3/5** counterfeits on the demo photos. Its regularization is `C = 0.01`. The experiment's all-data refit selects its own `C` and can disagree on individual demo photos. [Saved-fold metrics and per-fold settings](results/saved_folds_resnet/results.json)

## Run

```bash
python -m improve.evaluate evaluate --resnet-only
python demo.py unseen_test --model task2 --cam demo_out --output unseen_predictions.csv
```

The first command evaluates the five ResNet50 variants above and writes to `improve/results/saved_folds_resnet/`. The command without `--resnet-only` adds the ConvNeXt variants and writes to `improve/results/saved_folds/`. Add `--split cohort` to score the stricter source and marking folds. Use `extract` to precompute feature caches. The encoder weights download on first use.

The demo uses the checked-in checkpoint. To refit that configuration on the 112 development images, run:

```bash
python -c "from improve.evaluate import train_final; train_final(regularization=0.01)"
```

## Earlier nine-variant comparison

The original results and figure are retained below for reference. The saved-fold tables above are the reproducible reference for Tasks 2–4. The demo folder contains 11 photos with distinct decoded pixels from the training photos. Shared part or lot markings can still occur.

![comparison](results/comparison.png)

| Features | CV acc | CV bal. acc | CV precision | CV recall | CV F1 | CV confusion | Unseen acc | Unseen confusion |
|---|---:|---:|---:|---:|---:|---|---:|---|
| ResNet50 global (Task 1 features) | 74.5% | 77.3% | 0.59 | 0.86 | 0.70 | [[48,22],[5,31]] | 8/11 | [[4,2],[1,4]] |
| ResNet50 + texture (Task 2 features) | 74.5% | 77.3% | 0.59 | 0.86 | 0.70 | [[48,22],[5,31]] | 8/11 | [[4,2],[1,4]] |
| ResNet50 3x3 tiles | **82.1%** | **84.4%** | 0.67 | 0.92 | 0.78 | [[54,16],[3,33]] | 7/11 | [[6,0],[4,1]] |
| **ResNet50 global + tiles (final)** | 79.2% | 80.9% | 0.65 | 0.86 | 0.74 | [[53,17],[5,31]] | **8/11** | [[5,1],[2,3]] |
| ConvNeXt global | 67.0% | 73.0% | 0.51 | 0.92 | 0.65 | [[38,32],[3,33]] | 6/11 | [[1,5],[0,5]] |
| ConvNeXt 3x3 tiles | 80.2% | 81.6% | 0.66 | 0.86 | 0.75 | [[54,16],[5,31]] | 7/11 | [[2,4],[0,5]] |
| ConvNeXt global + tiles | 59.4% | 67.3% | 0.45 | 0.92 | 0.61 | [[30,40],[3,33]] | 6/11 | [[1,5],[0,5]] |
| ResNet50 global + tiles + texture | 79.2% | 80.9% | 0.65 | 0.86 | 0.74 | [[53,17],[5,31]] | 8/11 | [[5,1],[2,3]] |
| ResNet50 + ConvNeXt (all four) | 67.9% | 72.3% | 0.52 | 0.86 | 0.65 | [[41,29],[5,31]] | 7/11 | [[2,4],[0,5]] |

Confusion matrices: rows = true (authentic, counterfeit), columns = predicted. Counterfeit is the positive class.

The optional `add_original_dataset` experiment folds the demo lots into an exploratory training and evaluation loop. It is separate from the shipped checkpoint and the saved-fold comparison. See [Task 4](../task4/README.md) for the refreshed failure panel. The Grad-CAM heatmaps show contributions from the whole-chip branch.
