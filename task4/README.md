# Task 4: Failure analysis and security implications

Model analyzed: the final improved detector (ResNet50 global + 3x3 tiles + logistic regression, see [`improve/README.md`](../improve/README.md)). Held-out errors come from the team's primary folds (each image is scored by a model that never saw its chip group). Unseen errors come from `unseen_test/`.

```bash
python -m task4.failure_analysis     # writes everything in task4/results/
```

## a. Misclassified images

The model makes **22 errors on the 106 held-out images** (17 false positives, 5 false negatives) and **3 errors on the 11 unseen images** (1 FP, 2 FN). The full lists are in `results/cv_errors.csv` and `results/unseen_errors.csv`.

The errors are not scattered. **Every view of a chip lot fails together.** The 17 false positives are four complete lots: all 6 photos of A-O-08DIP 21-23, all 6 of A-J-28SOP 01-03, all 4 of A-D-16SOIC 06-07, plus one A-D-64QFP front. So the model judges "which collection does this look like," not individual surface defects.

![failure panel](results/failure_panel.png)

| Image | Error | P(counterfeit) | Likely reason |
|---|---|---:|---|
| A-O-08DIP-22F-D (Burr-Brown INA122P) | False positive | 0.92 | Its closest training match is a *counterfeit* SOIC of a different part. What they share is the photo setup (source O / "D" camera: pale purple background, same lighting). Source O is mostly counterfeit in training (12 of 18 images). |
| A-D-16SOIC-06F-D (Si8902B) | False positive | 0.85 | Its closest match is counterfeit C-E-16SOIC-08F: same part, same package, same camera. The only visible difference is the lot/date code (1942AFL05X vs 1335AFL0A4), which the model can't read. |
| C-T-08DIP-11F-SM (ADC0832CCN) | False negative | 0.03 | A remarked part. It matches authentic A-D-08DIP-06F (same part number, same "SM" camera). The tells are subtle: logo shape, font weight, lot-code format. |
| A-D-64QFP-08F-SM (STM32F103, unseen) | False positive | 0.51 | A borderline call on a part number absent from training. Three other photos of the same lot were classified correctly. Heat is on a corner and the pins, not the markings. |
| C-T-64QFP-11F-SM (STM32F103, unseen) | False negative | 0.38 | A human sees "ARM 7" instead of "ARM 2", origin CHN instead of MYS, a different lot code and bent pins. The model's nearest training match is an authentic AD 64QFP, a different part matched on package shape. |
| C-T-64QFP-13F-SM (STM32F103, unseen) | False negative | 0.31 | CHN origin, odd lot code, two large ejector-pin marks. Same story: matched on package outline, not on the markings. |

## b. What drives the decisions

- **Package shape and pins, not markings.** Grad-CAM heat sits on corners, pin rows and the package edge. It rarely lands on the logo, part number or lot code, which is where a human inspector looks first.
- **Photo conditions.** A classifier that sees only **7 numbers** (average color, color spread, and how much of the frame the chip fills, with no chip detail at all) catches **30 of 36** counterfeits (64.5% balanced accuracy vs. 80.9% for the full model). Lighting, background and camera setup carry a lot of the signal because each supplier's chips were photographed together.
- **Part/lot identity.** Training on the instructor's other STM32 lots and testing a held-out lot made accuracy collapse (improve/README). The model learns "this looks like lot X, and lot X was fake."
- **Where it does help:** tiled, higher-resolution features reduced false alarms (22 to 17), so fine surface detail does matter. It just isn't the dominant signal at this dataset size.

## c. Attacker's perspective

An attacker who knows (or guesses) how this detector works could get counterfeits through by:

1. **Matching the photo setup.** Submit counterfeits photographed with the same lighting, background and framing as genuine reference images. Since conditions alone get ~65% balanced accuracy, controlling them removes much of the model's evidence.
2. **Cloning the package, not perfecting the marking.** The model barely looks at the marking text, so a good package (right outline, clean pins, right finish) with a sloppy remark would likely pass. C-T-08DIP-11 already does this at P=0.03.
3. **Using a part number the model hasn't seen.** For new part families the model falls back to "which package looks similar." Every unseen STM32 counterfeit it missed was matched to an authentic chip of a different part.
4. **Blacktopping recycled parts.** A fresh coating gives a used chip a uniform, "new" surface. A texture-and-shape model trained on new authentic parts would likely accept it.
5. **Probing the model.** The output is a single probability with no rejection option, so an attacker with query access can tweak lighting, angle or surface finish until the score drops below 0.5. That's the same lever Task 3 measured with brightness.

**Mitigations:** standardized imaging (fixed lighting rig and background) so conditions can't be gamed; a marking-specific check (OCR of lot/date codes against the manufacturer's format, logo template matching); more authentic reference lots per part number; an "uncertain → send to X-ray/decap" band around 0.5 instead of a hard threshold.
