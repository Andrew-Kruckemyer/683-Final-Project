# Live demo runbook (13 min, Dec 9)

Run everything from a local clone in Terminal. No Colab: weights and features are cached on disk, nothing needs the network, and the Mac GPU (`mps`) runs each image in about a second.

## Night before / 30 min before class

```bash
cd ~/683-Final-Project            # wherever the repo is cloned
git pull
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
python demo.py unseen_test --cam demo_out   # first run downloads ResNet50 (~98 MB) and warms everything up
```

- Terminal: font size 20+, dark theme, window full screen. Clear history with `clear`.
- Keep a Finder window open on `demo_out/` for the heatmaps.
- Record a full run-through with QuickTime (File > New Screen Recording) as a backup.

## The run (commands in order)

| Time | What to say | Command |
|---|---|---|
| 0:00 | Problem: authentic vs counterfeit IC from one photo. Approach: frozen pretrained ResNet50 turns the chip into numbers, a small logistic regression decides. No deep training on ~100 images. | (slides) |
| 2:00 | Repo tour: one script per task. | `ls` |
| 2:30 | **One image, end to end.** Auto-crop, features, prediction, confidence, heatmap. | `python demo.py unseen_test/Counterfeit/C-T-64QFP-14F-SM.png --cam demo_out && open demo_out/C-T-64QFP-14F-SM_cam.png` |
| 4:00 | **Previously unseen images.** 11 photos from the instructor's original dataset that are not in our training data, incl. STM32 parts the model never saw. | `python demo.py unseen_test --cam demo_out --output unseen_predictions.csv` |
| 5:30 | Deliverable CSV format. | `cat unseen_predictions.csv` |
| 6:00 | Baseline vs. improved on the same unseen images. | `python demo.py unseen_test --model task1` |
| 7:00 | Task 2 results table / chart. | `open improve/results/comparison.png` |
| 8:30 | Task 3 robustness graph. | `open task3/artifacts/task3_brightness_performance.png` |
| 10:00 | Task 4: a false positive and two false negatives, with heatmaps. The model looks at corners and pins, not the marking text. | `open demo_out/A-D-64QFP-08F-SM_cam.png demo_out/C-T-64QFP-11F-SM_cam.png demo_out/C-T-64QFP-13F-SM_cam.png` |
| 12:00 | Wrap up, limits, questions. | |

## If something breaks

- Slow or stuck on `mps`: add `--device cpu` (about 4 s per image).
- No network in the room: fine, weights are already in `artifacts/`.
- Anything else: play the backup recording.
