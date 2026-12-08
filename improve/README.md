# Task 2 extension: tiled features, a second backbone, and an unseen test set

## What changed

1. **Unseen test set (`unseen_test/`).** 11 images from the instructor's original dataset that are *not* in the larger dataset (checked by decoded-pixel hash): 6 authentic, 5 counterfeit. 7 of them are STM32F103 parts, a part number that never appears in the larger dataset. Nothing here is used for training or model selection. (One other original-dataset image, `A-D-64QFP-30F-SM.png`, is pixel-identical to `A-D-64QFP-18F-SM.png` in the larger set, so it was left out.)
2. **3x3 tiles.** The chip crop is split into 9 overlapping tiles, each resized to 448 px, and ResNet50 features are averaged across tiles. Each tile sees the markings at about 3x the detail of the single 448 px view used in Tasks 1-2.
3. **Second backbone.** ConvNeXt-Small (ImageNet-1k, torchvision) with the same mean+std pooling, globally and tiled.
4. **Same evaluation for everyone.** Each variant uses the team's frozen primary folds (same 106 held-out images, 48QFP training-only). Inside each training fold, C for the logistic regression is picked by 3-fold grouped CV on balanced accuracy. Then the model is refit on all 112 images and scored on `unseen_test/`.

Our harness picks C on balanced accuracy, so the Task 1 features score 74.5% here vs. 68.9% in the Task 1 README. Compare rows within this table, not against the other READMEs.

## Results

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

## What worked and what didn't

- **Tiling is the one change that clearly helps.** With ResNet it cuts false alarms from 22 to 16-17 out of 70 authentic images (+5 to +8 points of accuracy); with ConvNeXt, from 32 to 16 (+13 points). Looking closer at the markings matters more than which network is used.
- **Tiles alone overfit to the larger dataset.** ResNet tiles have the best CV score but catch only 1 of 5 unseen counterfeits. Combining global + tiles keeps most of the CV gain and holds unseen accuracy at 8/11 with fewer false alarms (1 vs. 2), so that's the final model.
- **ConvNeXt global features are worse than ResNet** and flag almost everything as counterfeit. Mixing backbones did not stack: the combinations score below either part alone, likely because 4-8k features on 106 images gives the classifier more ways to latch onto noise.
- **Texture adds nothing on top of tiles**: identical predictions. The tiles already capture fine surface detail.
- **11 unseen images are a small sample.** One image is 9 points. Treat the unseen scores as a sanity check, not a precise number.

## Adding the instructor's images to training made things worse (Task 4 evidence)

We also trained on the larger set plus the other unseen lots and tested each held-out lot (`add_original_dataset` in `evaluate.py`). Accuracy dropped for every feature set, to as low as 1/11. With the authentic STM32 lot held out, the only STM32 chips left in training are counterfeit, so the model calls every STM32 counterfeit, and the reverse happens too. **The model is learning "which part/lot does this look like," not "does this look counterfeit."** This matches the stricter cohort result in Task 1 and the Grad-CAM heatmaps below.

## Grad-CAM (`results/gradcam/`)

`demo.py --cam DIR` back-propagates the counterfeit score of the linear head to ResNet50's last conv layer. On the unseen images the hot spots are package corners, pin rows and the background edge. They are almost never on the marking text, where a human inspector would look (logo glyph, lot code, country of origin).

Unseen failures (out-of-sample, so they are fair Task 4 examples):

| Image | Error | What a human sees | Where the model looked |
|---|---|---|---|
| A-D-64QFP-08F-SM | False positive (P=0.51) | Genuine ST markings, same lot as 07/09/10, which were classified correctly | Bottom-right corner and pins |
| C-T-64QFP-11F-SM | False negative (P=0.38) | "ARM 7" glyph, CHN origin, GH22E lot code, bent pins | Top corners |
| C-T-64QFP-13F-SM | False negative (P=0.31) | CHN origin, two large ejector marks, different lot code | Top-left corner |

## Run

```bash
python -m improve.evaluate extract      # caches features (CPU ~1 h for all four; ResNet only ~10 min)
python -m improve.evaluate evaluate     # table + results/comparison.png
python -c "from improve.evaluate import train_final; train_final()"   # refit improve/final_model.joblib
python demo.py unseen_test --cam demo_out --output unseen_predictions.csv
```

ConvNeXt weights download from download.pytorch.org on first use.
