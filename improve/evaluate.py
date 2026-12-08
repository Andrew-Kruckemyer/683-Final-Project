"""Improvement experiments (Task 2 extension).

Every variant is scored two ways:
  1. CV:     the team's frozen primary grouped folds on the larger dataset (same 106 held-out
             images as Tasks 1-3; 48QFP stays training-only). C is picked by inner grouped CV
             on the training portion only.
  2. Unseen: trained on all 112 larger-dataset images, tested on the 11 images from the
             instructor's original dataset that never appear in the larger dataset
             (unseen_test/). Includes STM32F103 parts the model has never seen.

Usage:
    python -m improve.evaluate extract --backbones resnet resnet_tiles convnext convnext_tiles
    python -m improve.evaluate evaluate
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from improve.features import ROOT, extract
import detect as baseline

OUT = ROOT / "improve" / "results"
UNSEEN = ROOT / "unseen_test"
CS = [0.0001, 0.001, 0.01, 0.1, 1.0]

VARIANTS = {
    "ResNet50 global (Task 1 features)": ["resnet"],
    "ResNet50 + texture (Task 2 features)": ["resnet", "texture"],
    "ResNet50 3x3 tiles": ["resnet_tiles"],
    "ResNet50 global + tiles": ["resnet", "resnet_tiles"],
    "ConvNeXt global": ["convnext"],
    "ConvNeXt 3x3 tiles": ["convnext_tiles"],
    "ConvNeXt global + tiles": ["convnext", "convnext_tiles"],
    "ResNet50 global + tiles + texture": ["resnet", "resnet_tiles", "texture"],
    "ResNet50 + ConvNeXt (all four)": ["resnet", "resnet_tiles", "convnext", "convnext_tiles"],
}


def data():
    rows = baseline.csvread(ROOT / "artifacts" / "assignments.csv")
    paths = [ROOT / r["path"] for r in rows]
    unseen = baseline.images(UNSEEN)
    return rows, paths, unseen


def features(names, paths, cache):
    parts = []
    for b in names:
        X = extract(paths, b, cache_name=cache)
        parts.append(X / np.sqrt(X.shape[1]))  # equalize block influence after scaling
    return np.hstack(parts)


def model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000, solver="liblinear"))


def pick_C(X, y, groups):
    best, best_score = None, -1
    k = min(3, len(set(groups)))
    for C in CS:
        pred = np.zeros_like(y)
        for tr, va in GroupKFold(k).split(X, y, groups):
            pred[va] = model(C).fit(X[tr], y[tr]).predict(X[va])
        s = balanced_accuracy_score(y, pred)
        if s > best_score:
            best, best_score = C, s
    return best


def metrics(y, p):
    return dict(
        n=int(len(y)),
        accuracy=float(accuracy_score(y, p)),
        balanced_accuracy=float(balanced_accuracy_score(y, p)),
        precision=float(precision_score(y, p, zero_division=0)),
        recall=float(recall_score(y, p, zero_division=0)),
        f1=float(f1_score(y, p, zero_division=0)),
        confusion=confusion_matrix(y, p, labels=[0, 1]).tolist(),
    )


def run_variant(name, blocks, rows, paths, unseen):
    X = features(blocks, paths, "larger")
    y = np.array([int(r["label"]) for r in rows])
    groups = np.array([r["group"] for r in rows])
    fold = np.array([int(r["fold"]) for r in rows])

    pred = np.full(len(y), -1)
    for f in (0, 1, 2):
        tr, va = fold != f, fold == f
        C = pick_C(X[tr], y[tr], groups[tr])
        pred[va] = model(C).fit(X[tr], y[tr]).predict(X[va])
    scored = fold >= 0
    cv = metrics(y[scored], pred[scored])

    Xu = features(blocks, unseen, "unseen")
    yu = np.array([int("Counterfeit" in p.parts) for p in unseen])
    C = pick_C(X, y, groups)
    final = model(C).fit(X, y)
    pu = final.predict(Xu)
    un = metrics(yu, pu)
    per_image = [dict(variant=name, image=p.name, truth=int(t), pred=int(q)) for p, t, q in zip(unseen, yu, pu)]
    return cv, un, C, per_image


def cmd_extract(args):
    rows, paths, unseen = data()
    for b in args.backbones:
        for cache, ps in (("larger", paths), ("unseen", unseen)):
            print(f"extracting {b} for {cache} ({len(ps)} images)", flush=True)
            extract(ps, b, dev=baseline.device(args.device), cache_name=cache)


def cmd_evaluate(args):
    rows, paths, unseen = data()
    OUT.mkdir(parents=True, exist_ok=True)
    table, images = [], []
    for name, blocks in VARIANTS.items():
        try:
            cv, un, C, per = run_variant(name, blocks, rows, paths, unseen)
        except FileNotFoundError as e:
            print(f"skip {name}: {e}")
            continue
        table.append(dict(variant=name, blocks="+".join(blocks), final_C=C, cv=cv, unseen=un))
        images += per
        print(f"{name:<34} CV acc {cv['accuracy']:.1%}  bal {cv['balanced_accuracy']:.1%}  F1 {cv['f1']:.2f} | "
              f"unseen {un['accuracy']:.1%} ({round(un['accuracy']*un['n'])}/{un['n']})", flush=True)
    (OUT / "results.json").write_text(json.dumps(table, indent=2))
    chart(table)
    with (OUT / "unseen_per_image.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(images[0]))
        w.writeheader()
        w.writerows(images)


def chart(table):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [t["variant"] for t in table][::-1]
    cv = [t["cv"]["accuracy"] * 100 for t in table][::-1]
    un = [t["unseen"]["accuracy"] * 100 for t in table][::-1]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(names) + 1.6))
    h = 0.36
    b1 = ax.barh(y + h / 2 + 0.02, cv, h, color="#257de0", label="Cross-validation (106 images, team folds)")
    b2 = ax.barh(y - h / 2 - 0.02, un, h, color="#f47230", label="Unseen original-dataset images (11)")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.0f}%",
                    va="center", fontsize=8, color="#333")
    ax.axvline(66.04, color="#888", lw=1, ls="--")
    ax.text(66.5, len(names) - 0.4, "always 'authentic' = 66%", fontsize=8, color="#666")
    ax.set_yticks(y, names, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy (%)")
    ax.grid(axis="x", color="#eee")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.09), ncol=2, fontsize=8, frameon=False)
    ax.set_title("Task 2 improvements: accuracy by feature set", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--backbones", nargs="+", default=["resnet", "resnet_tiles", "convnext", "convnext_tiles"])
    e.add_argument("--device", default="auto")
    e.set_defaults(func=cmd_extract)
    v = sub.add_parser("evaluate")
    v.set_defaults(func=cmd_evaluate)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()


# Lots in unseen_test/ (same printed lot code = same group, never split across train/test)
UNSEEN_LOTS = {
    "A-D-16SOIC-01F-SM.png": "Si8902B-1942AFL05X", "A-D-16SOIC-02F-SM.png": "Si8902B-1942AFL05X",
    "A-D-64QFP-07F-SM.png": "STM32-99166", "A-D-64QFP-08F-SM.png": "STM32-99166",
    "A-D-64QFP-09F-SM.png": "STM32-99166", "A-D-64QFP-10F-SM.png": "STM32-99166",
    "C-T-64QFP-11F-SM.png": "STM32-GH22E", "C-T-64QFP-12F-SM.png": "STM32-GH22E",
    "C-T-64QFP-13F-SM.png": "STM32-GH23V",
    "C-T-64QFP-14F-SM.png": "STM32-9905S", "C-T-64QFP-15F-SM.png": "STM32-9905S",
}


def add_original_dataset(blocks, rows, paths, unseen):
    """Train on all 112 larger images + the other unseen lots; test each held-out lot."""
    X = features(blocks, paths, "larger")
    y = np.array([int(r["label"]) for r in rows])
    g = np.array([r["group"] for r in rows])
    Xu = features(blocks, unseen, "unseen")
    yu = np.array([int("Counterfeit" in p.parts) for p in unseen])
    lots = np.array([UNSEEN_LOTS[p.name] for p in unseen])
    pred = np.zeros_like(yu)
    for lot in sorted(set(lots)):
        te = lots == lot
        Xt, yt, gt = np.vstack([X, Xu[~te]]), np.r_[y, yu[~te]], np.r_[g, lots[~te]]
        C = pick_C(Xt, yt, gt)
        pred[te] = model(C).fit(Xt, yt).predict(Xu[te])
    return metrics(yu, pred)


FINAL_BLOCKS = ["resnet", "resnet_tiles"]
FINAL_PATH = ROOT / "improve" / "final_model.joblib"


def train_final(extra_unseen=False):
    """Refit the chosen improved model (ResNet50 global + 3x3 tiles) on all development images."""
    import joblib

    rows, paths, unseen = data()
    X = features(FINAL_BLOCKS, paths, "larger")
    y = np.array([int(r["label"]) for r in rows])
    g = np.array([r["group"] for r in rows])
    if extra_unseen:
        X = np.vstack([X, features(FINAL_BLOCKS, unseen, "unseen")])
        y = np.r_[y, [int("Counterfeit" in p.parts) for p in unseen]]
        g = np.r_[g, [UNSEEN_LOTS[p.name] for p in unseen]]
    C = pick_C(X, y, g)
    pipe = model(C).fit(X, y)
    joblib.dump(dict(model=pipe, blocks=FINAL_BLOCKS, C=C, n_train=len(y)), FINAL_PATH)
    print(f"saved {FINAL_PATH.name}: blocks={FINAL_BLOCKS} C={C} trained on {len(y)} images")
