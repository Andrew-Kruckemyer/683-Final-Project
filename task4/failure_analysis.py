"""Task 4: failure analysis of the final model (ResNet50 global + 3x3 tiles).

Produces, under task4/results/:
  cv_errors.csv        every misclassified held-out image on the team's primary folds
  unseen_errors.csv    misclassified images in unseen_test/
  failure_panel.png    6 failures: image | Grad-CAM | most similar training image
  shortcut_check.json  how far 7 numbers about colour/brightness/framing get on their own

Run:  python -m task4.failure_analysis
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import detect as B  # noqa: E402
import demo  # noqa: E402
from improve import evaluate as E  # noqa: E402

OUT = ROOT / "task4" / "results"
CV_CASES = ["Authentic/A-O-08DIP-22F-D.png", "Authentic/A-D-16SOIC-06F-D.PNG", "Counterfeit/C-T-08DIP-11F-SM.png"]
UNSEEN_CASES = ["A-D-64QFP-08F-SM.png", "C-T-64QFP-11F-SM.png", "C-T-64QFP-13F-SM.png"]


def nearest(pipe, X_train, x, names, labels):
    z = pipe.steps[0][1].transform(np.vstack([X_train, x[None]]))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    sims = z[:-1] @ z[-1]
    i = int(sims.argmax())
    return names[i], labels[i], float(sims[i])


def shortcut_check(paths, y, splits):
    def stats(p):
        im = B.rgb(p)
        a = np.asarray(im.resize((256, 192)), float) / 255
        box = B.crop(im)[1]
        frac = (box[2] - box[0]) * (box[3] - box[1]) / (im.width * im.height)
        return [*a.mean((0, 1)), *a.std((0, 1)), frac]

    X = np.array([stats(p) for p in paths])
    models, _ = E.fit_primary_models(X, y, splits)
    pred = np.full(len(y), -1)
    for fold, (_, validation, _) in splits.items():
        pred[validation] = models[fold].predict(X[validation])
    scored = pred >= 0
    return E.metrics(y[scored], pred[scored])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, paths, unseen = E.data()
    y = np.array([int(r["label"]) for r in rows])
    fold = np.array([int(r["fold"]) for r in rows])
    ids = [r["image_id"] for r in rows]
    X = E.features(E.FINAL_BLOCKS, paths, "larger")
    Xu = E.features(E.FINAL_BLOCKS, unseen, "unseen")
    yu = np.array([int("Counterfeit" in p.parts) for p in unseen])

    # Held-out errors on the team's folds
    splits = E.primary_fold_splits(rows)
    models, selected_C = E.fit_primary_models(X, y, splits)
    B.save(OUT / "config.json", {
        "assignments_sha256": B.sha(B.OUT / "assignments.csv"),
        "inner_assignments_sha256": B.sha(B.OUT / "inner_assignments.csv"),
        "selection": "Balanced accuracy on saved Task 1 primary inner folds",
        "selected_C_by_outer_fold": selected_C,
    })
    errs = []
    for i, r in enumerate(rows):
        f = fold[i]
        if f < 0:
            continue
        m = models[f]
        prob = float(m.predict_proba(X[i : i + 1])[0, 1])
        if int(prob >= 0.5) != y[i]:
            errs.append(dict(image_id=ids[i], true_label=int(y[i]), p_counterfeit=round(prob, 3),
                             error="false positive" if y[i] == 0 else "false negative",
                             family=r["family"], source=r["source"], photo_setup=r["acquisition"], fold=int(f)))
    with (OUT / "cv_errors.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(errs[0]))
        w.writeheader()
        w.writerows(errs)

    # Errors on the unseen images (model trained on all 112)
    import joblib

    final = joblib.load(E.FINAL_PATH)["model"]
    pu = final.predict_proba(Xu)[:, 1]
    uerrs = [dict(image=p.name, true_label=int(t), p_counterfeit=round(float(q), 3),
                  error="false positive" if t == 0 else "false negative")
             for p, t, q in zip(unseen, yu, pu) if int(q >= 0.5) != t]
    with (OUT / "unseen_errors.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(uerrs[0]))
        w.writeheader()
        w.writerows(uerrs)

    # Panel: image | Grad-CAM | most similar training image
    dev = B.device("cpu")
    enc = B.encoder(dev)
    cases = []
    for cid in CV_CASES:
        i = ids.index(cid)
        tr = np.where(fold != fold[i])[0]
        m = models[fold[i]]
        nn = nearest(m, X[tr], X[i], [ids[j] for j in tr], y[tr])
        cases.append((paths[i], y[i], float(m.predict_proba(X[i : i + 1])[0, 1]), m, nn, "held-out fold"))
    for name in UNSEEN_CASES:
        k = [p.name for p in unseen].index(name)
        nn = nearest(final, X, Xu[k], ids, y)
        cases.append((unseen[k], yu[k], float(pu[k]), final, nn, "demo holdout"))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(cases), 3, figsize=(10, 3.2 * len(cases)))
    lab = {0: "authentic", 1: "counterfeit"}
    for row, (p, t, prob, pipe, (nn_id, nn_y, sim), where) in zip(axes, cases):
        cam_path = OUT / "cams" / f"{p.stem}.png"
        demo.gradcam(p, enc, dev, pipe, "improved", cam_path)
        cam = Image.open(cam_path)
        w, h = cam.size
        row[0].imshow(cam.crop((0, int(h * 0.16), w // 2, h)))
        row[1].imshow(cam.crop((w // 2, int(h * 0.16), w, h)))
        nn_im = B.crop(B.rgb(ROOT / "Larger IC dataset" / nn_id))[0]
        row[2].imshow(nn_im)
        kind = "FALSE POSITIVE" if t == 0 else "FALSE NEGATIVE"
        row[0].set_title(f"{p.name} ({where})\ntrue {lab[t]}, P(counterfeit)={prob:.2f}: {kind}", fontsize=9)
        row[1].set_title("Grad-CAM: whole-chip branch", fontsize=9)
        row[2].set_title(f"Most similar training image:\n{Path(nn_id).name} ({lab[nn_y]})", fontsize=9)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "failure_panel.png", dpi=90)
    plt.close(fig)

    sc = shortcut_check(paths, y, splits)
    (OUT / "shortcut_check.json").write_text(json.dumps(sc, indent=2))
    print(f"{len(errs)} CV errors, {len(uerrs)} unseen errors")
    print(f"colour/brightness/framing only: acc {sc['accuracy']:.1%}, bal {sc['balanced_accuracy']:.1%}, cm {sc['confusion']}")


if __name__ == "__main__":
    main()
