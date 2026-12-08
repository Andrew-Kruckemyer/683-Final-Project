"""Task 3 rerun on the final improved model (ResNet50 global + 3x3 tiles).

Same design as task3/brightness.py: fold models are trained on original images only, then
score the held-out images at brightness 0.10x (dim), 1.00x (original) and 2.00x (bright).

Run:  python -m task3.improved_brightness
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import detect as B  # noqa: E402
from improve import evaluate as E  # noqa: E402
from improve.features import ResNet, extract_one  # noqa: E402

OUT = ROOT / "task3" / "artifacts" / "improved"
FACTORS = {"Dim (0.10x)": 0.10, "Original (1.00x)": 1.00, "Bright (2.00x)": 2.00}


def features_at(paths, factor, net):
    original_rgb = B.rgb
    B.rgb = lambda p: ImageEnhance.Brightness(original_rgb(p)).enhance(factor)
    try:
        g = np.stack([extract_one(p, net, False) for p in paths])
        t = np.stack([extract_one(p, net, True) for p in paths])
    finally:
        B.rgb = original_rgb
    return np.hstack([g / np.sqrt(g.shape[1]), t / np.sqrt(t.shape[1])])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, paths, _ = E.data()
    y = np.array([int(r["label"]) for r in rows])
    g = np.array([r["group"] for r in rows])
    fold = np.array([int(r["fold"]) for r in rows])
    X = E.features(E.FINAL_BLOCKS, paths, "larger")
    models = {f: E.model(E.pick_C(X[fold != f], y[fold != f], g[fold != f])).fit(X[fold != f], y[fold != f])
              for f in (0, 1, 2)}
    net = ResNet(B.device("auto"))
    held = np.where(fold >= 0)[0]
    results = {}
    for name, factor in FACTORS.items():
        Xc = X[held] if factor == 1.0 else features_at([paths[i] for i in held], factor, net)
        pred = np.array([models[fold[i]].predict(Xc[k : k + 1])[0] for k, i in enumerate(held)])
        results[name] = E.metrics(y[held], pred)
        m = results[name]
        print(f"{name:<18} acc {m['accuracy']:.1%} bal {m['balanced_accuracy']:.1%} recall {m['recall']:.1%} cm {m['confusion']}", flush=True)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
