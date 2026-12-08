# Task 4: Failure analysis and security implications

The analysis uses the Task 2 whole-chip and tiled ResNet50 model. For the 106 primary validation images, it rebuilds the same fold models as Tasks 2 and 3 using the saved inner folds. For the 11 demo photos in `unseen_test/`, it uses the shipped checkpoint. [Fold settings](results/config.json)

```bash
python -m task4.failure_analysis     # writes everything in task4/results/
```

## a. Misclassified images

The model makes **22 errors on the 106 held-out images** (17 false positives, 5 false negatives) and **3 errors on the 11 demo photos** (1 FP, 2 FN). The full lists are in `results/cv_errors.csv` and `results/unseen_errors.csv`.

Several marking groups account for most false alarms: all 6 photos of A-O-08DIP 21-23, all 6 of A-J-28SOP 01-03, all 4 of A-D-16SOIC 06-07, plus one A-D-64QFP front. The clustering suggests that shared appearance or acquisition conditions contribute to the errors.

![failure panel](results/failure_panel.png)

| Image | Error | P(counterfeit) | Likely reason |
|---|---|---:|---|
| A-O-08DIP-22F-D (Burr-Brown INA122P) | False positive | 1.000 | Its closest training match is a *counterfeit* SOIC of a different part. What they share is the photo setup (source O / "D" camera: pale purple background, same lighting). Source O is mostly counterfeit in training (12 of 18 images). |
| A-D-16SOIC-06F-D (Si8902B) | False positive | 0.999 | Its closest match is counterfeit C-E-16SOIC-08F: same part, same package, same camera. One visible difference is the lot/date code (1942AFL05X vs 1335AFL0A4). |
| C-T-08DIP-11F-SM (ADC0832CCN) | False negative | 0.028 | A remarked part. It matches authentic A-D-08DIP-06F (same part number, same "SM" camera). The tells are subtle: logo shape, font weight, lot-code format. |
| A-D-64QFP-08F-SM (STM32F103, demo) | False positive | 0.51 | A borderline call. Three other photos of the same lot were classified correctly. Heat is on a corner and the pins, not the markings. |
| C-T-64QFP-11F-SM (STM32F103, demo) | False negative | 0.38 | A human sees "ARM 7" instead of "ARM 2", origin CHN instead of MYS, a different lot code and bent pins. The nearest training image is an authentic 64QFP with a similar package and different printed markings. |
| C-T-64QFP-13F-SM (STM32F103, demo) | False negative | 0.31 | CHN origin, odd lot code, two large ejector-pin marks. Its nearest training image is an authentic 64QFP with a similar package outline. |

## b. What drives the decisions

- **Package shape, pins, and markings.** Whole-chip Grad-CAM often highlights corners or pin rows. Some heatmaps also overlap printed text. The tiled branch has separate features and its contributions are outside the scope of these heatmaps.
- **Photo conditions.** A classifier that sees only **7 numbers** (average color, color spread, and how much of the frame the chip fills, with no chip detail at all) catches **30 of 36** counterfeits and falsely flags **50 of 70** authentic photos. Its **55.95%** balanced accuracy compares with **80.91%** for the full model. Photo conditions may carry some class information.
- **Part and lot identity.** Several errors cluster by marking group, consistent with the model relying on similarities within a lot. The samples and heatmaps leave the specific causes uncertain.
- **Tiled features.** Higher-resolution views reduced false alarms from 25 to 17 on the saved folds. Higher-resolution views may preserve useful surface detail.

## c. Attacker's perspective

An attacker who knows (or guesses) how this detector works could get counterfeits through by:

1. **Matching the photo setup.** Submit counterfeits photographed with the same lighting, background and framing as genuine reference images. The brightness tests show that changes in imaging conditions can shift predictions.
2. **Cloning the package, not perfecting the marking.** A familiar package outline can make a remarked chip resemble an authentic example. The C-T-08DIP-11 false negative shows the risk.
3. **Using a part number the model hasn't seen.** For new part families the model falls back to "which package looks similar." The two missed STM32 demo photos have a similar package to their authentic nearest training image.
4. **Blacktopping recycled parts.** A fresh coating gives a used chip a uniform, "new" surface. A texture-and-shape model trained on new authentic parts would likely accept it.
5. **Probing the model.** The output is a single probability with no rejection option, so an attacker with query access can tweak lighting, angle or surface finish until the score drops below 0.5. That's the same lever Task 3 measured with brightness.

**Mitigations:** standardized imaging (fixed lighting rig and background) so conditions can't be gamed; a marking-specific check (OCR of lot/date codes against the manufacturer's format, logo template matching); more authentic reference lots per part number; an "uncertain → send to X-ray/decap" band around 0.5 instead of a hard threshold.
