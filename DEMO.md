# Live demo runbook (13 min, Dec 9)

Run everything from a local clone in Terminal. No Colab: weights and features are cached on disk, nothing needs the network, and the Mac GPU (`mps`) runs each image in about 0.3 s after a ~10 s model load.

## Night before / 30 min before class

```bash
cd ~/683-Final-Project            # wherever the repo is cloned
git pull
source .venv/bin/activate          # first time only: uv venv --python 3.12 .venv && uv pip install -r requirements-lock.txt
python demo.py unseen_test --cam demo_out   # warm-up; expect 8/11. First run ever downloads ResNet50 (~98 MB)
```

- Terminal: one full-width window (no split panes), font size 20+, dark theme. Clear history with `clear`.
- Python must be 3.12: `python --version` inside the venv. 3.13/3.14 cannot install `torch==2.8.0`.
- Keep a Finder window open on `demo_out/` for the heatmaps.
- Record a full run-through with QuickTime (File > New Screen Recording) as a backup.

## The run (13 min: ~4 slides, ~5 live, ~3.5 slides, ~0.5 questions)

Slides are kept outside the repo; speaker notes on each slide have the timing.

| Time | Where | What |
|---|---|---|
| 0:00-4:00 | Slides 1-4 | Problem, data, approach (Task 1a), evaluation + whole-chip confusion matrix at 70.75% (Task 1c) |
| 4:00 | Slide 5 "Live demo" | Switch to Terminal |
| 4:00-5:30 | Terminal | One demo chip end to end: `python demo.py unseen_test/Counterfeit/C-T-64QFP-14F-SM.png --cam demo_out && open demo_out/C-T-64QFP-14F-SM_cam.png` |
| 5:30-7:00 | Terminal | All 11 demo images vs. truth: `python demo.py unseen_test --cam demo_out --output unseen_predictions.csv` |
| 7:00-7:45 | Terminal | Deliverable CSV: `cat unseen_predictions.csv` |
| 7:45-9:00 | Terminal | Run the whole-chip baseline with `python demo.py unseen_test --model task1`. Both checkpoints score 8/11. Task 1 catches 4 of 5 counterfeits and Task 2 catches 3 of 5. |
| 9:00-12:30 | Slides 6-9 | Task 2 chart, Task 3 brightness, Task 4 failures (open `demo_out/C-T-64QFP-11F-SM_cam.png` live if time allows), attacker view |
| 12:30-13:00 | | Questions |

Explain the validation result as one change. Adding tiles moved primary accuracy from **70.75%** to **79.25%**, with eight fewer false alarms and one fewer missed counterfeit. Describe the 11-photo demo separately.

## If something breaks

- Slow or stuck on `mps`: add `--device cpu` (about 4 s per image).
- No network in the room: fine, weights are already in `artifacts/`.
- Anything else: play the backup recording.
