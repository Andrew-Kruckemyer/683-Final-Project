"""Train the Task 1 whole-chip baseline or classify a folder of IC images."""

import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import re
import sys
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np
from PIL import Image, ImageOps, ImageDraw
from scipy import ndimage
from scipy.fft import dctn
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score,
)
from threadpoolctl import threadpool_limits
import joblib

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
TASK1_OUT = ROOT / "improve" / "results" / "task1"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SEED = 683
CONFIG = dict(
    seed=SEED,
    encoder="ResNet50 ImageNet1K V2",
    weights_url="https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
    input_size=448,
    features="last_feature_map_spatial_mean_and_std_4096",
    crop="largest_border_contrast_component_threshold30_margin12percent",
    C=[0.001, 0.01, 0.1, 1, 10],
    scaling=["standard", "unit_norm"],
    class_weight=[None, "balanced"],
    threshold=0.5,
    selection="inner grouped pooled accuracy, balanced accuracy then F1 tie breaks; stable candidate order",
    evaluation="3 primary grouped folds; 2 training-only inner folds; separate 3 conservative cohort folds; singleton-family cohorts training-only",
)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def csvread(p):
    with Path(p).open(newline="") as f:
        return list(csv.DictReader(f))


def csvsave(p, rows, fields=None):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in EXT)


def rgb(p):
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
        bg = Image.new("RGBA", im.size, "white")
        return Image.alpha_composite(bg, im).convert("RGB")


def crop(im):
    small = ImageOps.contain(im, (640, 640))
    a = np.asarray(small, dtype=np.float32)

    # Estimate the background color from the thumbnail's outer edges.
    border = np.concatenate(
        [
            a[:8].reshape(-1, 3),
            a[-8:].reshape(-1, 3),
            a[:, :8].reshape(-1, 3),
            a[:, -8:].reshape(-1, 3),
        ]
    )
    mask = np.linalg.norm(a - np.median(border, axis=0), axis=2) > 30
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(mask, iterations=2))
    labels, n = ndimage.label(mask)
    if not n:
        return im, (0, 0, *im.size)

    # Ignore the background label and find the largest foreground component.
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    y, x = np.where(labels == counts.argmax())
    if len(x) < mask.size * 0.001:
        return im, (0, 0, *im.size)

    # Map the region back to the original image and add a crop margin.
    sx, sy = im.width / small.width, im.height / small.height
    l, t = x.min() * sx, y.min() * sy
    r, b = (x.max() + 1) * sx, (y.max() + 1) * sy
    m = 0.12 * max(r - l, b - t)
    box = (
        max(0, int(l - m)),
        max(0, int(t - m)),
        min(im.width, int(np.ceil(r + m))),
        min(im.height, int(np.ceil(b + m))),
    )
    return im.crop(box), box


def phash(im):
    d = dctn(np.asarray(im.convert("L").resize((32, 32)), dtype=float), norm="ortho")[
        :8, :8
    ].ravel()[1:]
    return d > np.median(d)


def identity(stem):
    match = re.fullmatch(r"([AC])-([A-Z]+)-(\d+[A-Z]+)-(\d+)([FB])-([A-Z]+)", stem)
    if not match:
        raise ValueError("Unrecognized identity: " + stem)
    label, source, family, number, view, acq = match.groups()
    number = int(number)
    chip = f"{label}-{source}-{family}-{number:02}"
    group = chip
    # Conservative merges from visually reviewed marking/geometry/transform similarities.
    if label == "A" and source == "O":
        group = "A-O-08DIP-21to23"
    if label == "A" and family == "64QFP" and 24 <= number <= 33:
        group = "A-D-64QFP-24to33"
    if label == "C" and source == "O":
        group = "C-O-08DIP-36to48"
    if label == "C" and family == "64QFP" and number in [12, 40, 41]:
        group = "C-T-64QFP-12-40-41"
    if label == "C" and family == "64QFP" and number in [13, 42]:
        group = "C-T-64QFP-13-42"
    if family == "48QFP":
        group = "C-T-48QFP-all"
    cohort = f"{label}-{source}-{family}"
    if label == "A" and family == "64QFP":
        cohort += "-SM14to18" if number < 24 else "-D24to33" if number <= 33 else "-D34to35"
    if label == "C" and family == "64QFP":
        cohort = group
    return int(label == "C"), source, family, chip, view, acq, group, cohort


def partitions(rows, key, n, seed):
    groups = sorted({r[key] for r in rows})
    family_groups = defaultdict(set)
    for r in rows:
        family_groups[r["family"]].add(r[key])
    always = {g for gg in family_groups.values() if len(gg) == 1 for g in gg}
    eligible = [g for g in groups if g not in always]
    counts = np.array(
        [
            [sum(r[key] == g and int(r["label"]) == c for r in rows) for c in [0, 1]]
            for g in eligible
        ]
    )
    target = counts.sum(0) / n
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(6000):
        assignment = rng.integers(n, size=len(eligible))
        mapping = dict(zip(eligible, assignment))
        total = np.array([counts[assignment == f].sum(0) for f in range(n)])
        if (total == 0).any():
            continue
        if any(
            len({mapping[g] for g in gg if g in mapping}) == 1 and not (gg & always)
            for gg in family_groups.values()
        ):
            continue
        score = float((((total - target) / target) ** 2).sum())
        if best is None or score < best[0]:
            best = score, mapping
    if best is None:
        raise ValueError("Cannot construct independent represented-family folds")
    return {g: -1 if g in always else int(best[1][g]) for g in groups}


def prepare(args):
    if (OUT / "protocol.json").exists():
        raise FileExistsError("Protocol already frozen; reuse it")
    rows = []
    hashes = []
    chashes = []
    for p in images(ROOT / "Larger IC dataset"):
        label, source, family, chip, view, acq, group, cohort = identity(p.stem)
        if p.parent.name not in ["Authentic", "Counterfeit"] or label != int(
            p.parent.name == "Counterfeit"
        ):
            raise ValueError("Ambiguous folder label")
        im = rgb(p)
        ci, box = crop(im)
        with Image.open(p) as original:
            mode = original.mode
        rows.append(
            dict(
                image_id=p.relative_to(ROOT / "Larger IC dataset").as_posix(),
                path=p.relative_to(ROOT).as_posix(),
                label=label,
                family=family,
                source=source,
                acquisition=acq,
                chip=chip,
                view=view,
                group=group,
                cohort=cohort,
                width=im.width,
                height=im.height,
                mode=mode,
                sha256=sha(p),
                pixel_sha256=hashlib.sha256(np.asarray(im).tobytes()).hexdigest(),
                crop_box=json.dumps(box),
            )
        )
        hashes.append(phash(im))
        chashes.append(phash(ci))
    pairs = []
    for i, a in enumerate(rows):
        for j in range(i + 1, len(rows)):
            b = rows[j]
            raw = int(np.count_nonzero(hashes[i] != hashes[j]))
            cropped = int(np.count_nonzero(chashes[i] != chashes[j]))
            exact = a["pixel_sha256"] == b["pixel_sha256"]
            pairs.append(
                dict(
                    image_a=a["image_id"],
                    image_b=b["image_id"],
                    raw_phash_distance=raw,
                    crop_phash_distance=cropped,
                    exact=exact,
                    similarity_candidate=exact or min(raw, cropped) <= 6,
                    same_group=a["group"] == b["group"],
                )
            )
            if exact and a["group"] != b["group"]:
                raise ValueError(
                    "Unexpected exact duplicate across groups; review before training"
                )
    primary = partitions(rows, "group", 3, SEED)
    cohorts = partitions(rows, "cohort", 3, SEED)
    for r in rows:
        r.update(fold=primary[r["group"]], cohort_fold=cohorts[r["cohort"]])
    csvsave(OUT / "assignments.csv", rows)
    csvsave(OUT / "audit/pairwise_similarity.csv", pairs)
    for page in range((len(rows) + 23) // 24):
        sheet = Image.new("RGB", (1200, 1380), "white")
        draw = ImageDraw.Draw(sheet)
        for j, r in enumerate(rows[page * 24 : page * 24 + 24]):
            im = crop(rgb(ROOT / r["path"]))[0]
            thumb = ImageOps.contain(im, (290, 195))
            x = j % 4 * 300
            y = j // 4 * 230
            sheet.paste(thumb, (x, y))
            draw.text((x, y + 196), Path(r["path"]).name, fill="black")
        sheet.save(OUT / f"audit/crops_{page+1}.jpg")
    save(OUT / "config.json", CONFIG)
    save(
        OUT / "protocol.json",
        dict(
            frozen_utc=datetime.now(timezone.utc).isoformat(),
            config_sha256=sha(OUT / "config.json"),
            assignments_sha256=sha(OUT / "assignments.csv"),
            objective="New grouped chips/captures in represented families, within this collection; secondary broader marking/source-cohort holdout.",
            single_cohort_family="48QFP six images training-only in all folds; no independent group available. Never scored as held-out.",
            selection="One fixed pretrained encoder. Classifier selected in training-only inner grouped folds. No outer metric used for selection.",
            caution="56 filename chip IDs are unverified; 35 conservative primary groups, 15 broader cohorts. Shared lot/source cues remain. Similarity hashes flag common silhouettes, not established identity.",
            positive_label=1,
            official_test="None found; small dataset excluded entirely.",
            grid=[
                dict(C=c, scaling=s, class_weight=w)
                for c, s, w in itertools.product(
                    CONFIG["C"], CONFIG["scaling"], CONFIG["class_weight"]
                )
            ]
            + [
                dict(
                    classifier=k,
                    C=c,
                    scaling=s,
                    class_weight=w,
                    **({"gamma": "scale"} if k == "rbf" else {}),
                )
                for k, c, s, w in itertools.product(
                    ["linear", "rbf"], [0.1, 1, 10], CONFIG["scaling"], CONFIG["class_weight"]
                )
            ],
        ),
    )
    summary = dict(
        image_count=len(rows),
        class_balance=dict(Counter(r["label"] for r in rows)),
        inferred_chips=len({r["chip"] for r in rows}),
        primary_groups=len(primary),
        cohorts=len(cohorts),
        evaluated_images=sum(r["fold"] >= 0 for r in rows),
        training_only_images=sum(r["fold"] < 0 for r in rows),
        exact_duplicate_pairs=sum(p["exact"] for p in pairs),
        similarity_candidates=sum(p["similarity_candidate"] for p in pairs),
        families={
            f: dict(Counter(r["label"] for r in rows if r["family"] == f))
            for f in sorted({r["family"] for r in rows})
        },
        folds={
            str(f): dict(Counter(r["label"] for r in rows if r["fold"] == f)) for f in range(3)
        },
    )
    save(OUT / "audit/summary.json", summary)
    print(json.dumps(summary, indent=2))


def setup():
    rows = csvread(OUT / "assignments.csv")
    p = read(OUT / "protocol.json")
    assert (
        sha(OUT / "assignments.csv") == p["assignments_sha256"]
        and sha(OUT / "config.json") == p["config_sha256"]
    )
    for r in rows:
        assert sha(ROOT / r["path"]) == r["sha256"]
    return rows, p


def device(choice):
    import torch

    return (
        choice
        if choice != "auto"
        else (
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
    )


def encoder(dev):
    import torch
    from torchvision.models import resnet50

    torch.set_num_threads(4)
    model = resnet50(weights=None)
    path = OUT / "resnet50-11ad3fa6.pth"
    state = (
        torch.load(path, map_location="cpu", weights_only=True)
        if path.exists()
        else torch.hub.load_state_dict_from_url(
            CONFIG["weights_url"], model_dir=str(OUT), map_location="cpu", check_hash=True
        )
    )
    model.load_state_dict(state)
    return model.eval().requires_grad_(False).to(dev)


def feature(p, model, dev):
    import torch

    im = crop(rgb(p))[0]
    side = max(im.size)
    square = Image.new("RGB", (side, side), "white")
    square.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    a = np.asarray(square.resize((448, 448), Image.Resampling.BICUBIC), dtype=np.float32) / 255
    a = (a - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    with torch.inference_mode():
        x = torch.from_numpy(a.transpose(2, 0, 1).copy()).unsqueeze(0).to(dev)
        for layer in [
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
        ]:
            x = layer(x)
        return torch.cat([x.mean((2, 3)), x.std((2, 3), unbiased=False)], 1).cpu().numpy()[0]


def extract(args):
    rows, p = setup()
    dev = device(args.device)
    model = encoder(dev)
    values = []
    for i, r in enumerate(rows):
        values.append(feature(ROOT / r["path"], model, dev))
        if i % 10 == 0:
            print(f"Encoded {i+1}/{len(rows)} ({dev})", flush=True)
    np.save(OUT / "features.npy", np.asarray(values, dtype=np.float32))
    save(
        OUT / "features_metadata.json",
        dict(
            config_sha256=p["config_sha256"],
            assignments_sha256=p["assignments_sha256"],
            encoder_sha256=sha(OUT / "resnet50-11ad3fa6.pth"),
            features_sha256=sha(OUT / "features.npy"),
            image_ids=[r["image_id"] for r in rows],
            device=dev,
        ),
    )


def classifier(params):
    head = (
        SVC(
            C=params["C"],
            kernel=params["classifier"],
            gamma=params.get("gamma", "scale"),
            class_weight=params["class_weight"],
            random_state=SEED,
        )
        if params.get("classifier") in ["linear", "rbf"]
        else LogisticRegression(
            C=params["C"],
            class_weight=params["class_weight"],
            solver="liblinear",
            max_iter=3000,
            random_state=SEED,
        )
    )
    return make_pipeline(
        StandardScaler() if params["scaling"] == "standard" else Normalizer(), head
    )


def probability_like(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    # Monotonic encoding of SVM margin; not calibrated probability.
    return 1 / (1 + np.exp(-np.clip(model.decision_function(x), -50, 50)))


def metrics(y, p):
    return dict(
        sample_count=len(y),
        accuracy=float(accuracy_score(y, p)),
        precision=float(precision_score(y, p, zero_division=0)),
        recall=float(recall_score(y, p, zero_division=0)),
        f1=float(f1_score(y, p, zero_division=0)),
        balanced_accuracy=float(balanced_accuracy_score(y, p)),
        confusion_matrix=confusion_matrix(y, p, labels=[0, 1]).tolist(),
    )


def inner_splits(rows, indices, key, seed):
    # Keep the outer-training singleton families in inner training too.
    subset = [rows[i] for i in indices]
    mapping = partitions(subset, key, 2, seed)
    return [
        (
            np.array([i for i in indices if mapping[rows[i][key]] != f]),
            np.array([i for i in indices if mapping[rows[i][key]] == f]),
        )
        for f in range(2)
    ]


def select(x, y, rows, indices, key, grid, seed):
    splits = inner_splits(rows, indices, key, seed)
    evaluated = np.concatenate([va for _, va in splits])
    records = []
    for params in grid:
        pred = np.full(len(y), -1)
        for tr, va in splits:
            assert not ({rows[i][key] for i in tr} & {rows[i][key] for i in va})
            pred[va] = classifier(params).fit(x[tr], y[tr]).predict(x[va])
        records.append(dict(params=params, metrics=metrics(y[evaluated], pred[evaluated])))
    best = max(
        records,
        key=lambda r: (
            r["metrics"]["accuracy"],
            r["metrics"]["balanced_accuracy"],
            r["metrics"]["f1"],
        ),
    )
    return best, records, splits


def train(args):
    rows, protocol = setup()
    meta = read(OUT / "features_metadata.json")
    assert (
        sha(OUT / "features.npy") == meta["features_sha256"]
        and meta["assignments_sha256"] == protocol["assignments_sha256"]
    )
    x = np.load(OUT / "features.npy")
    y = np.array([int(r["label"]) for r in rows])
    results = {}
    inner_records = []

    with threadpool_limits(limits=2):
        for name, key, foldkey in [
            ("primary", "group", "fold"),
            ("cohort", "cohort", "cohort_fold"),
        ]:
            folds = np.array([int(r[foldkey]) for r in rows])
            scores = np.full(len(y), np.nan)
            pred = np.full(len(y), -1)
            details = []
            for f in range(3):
                tr = np.where(folds != f)[0]
                va = np.where(folds == f)[0]
                assert not ({rows[i][key] for i in tr} & {rows[i][key] for i in va})
                assert {rows[i]["family"] for i in va} <= {rows[i]["family"] for i in tr}
                best, search, splits = select(x, y, rows, tr, key, protocol["grid"], SEED + f)
                for k, (it, iv) in enumerate(splits):
                    assert not (set(it) | set(iv)) & set(va)
                    inner_records.extend(
                        dict(
                            evaluation=name,
                            outer_fold=f,
                            inner_fold=k,
                            role=role,
                            image_id=rows[i]["image_id"],
                        )
                        for role, ii in [("train", it), ("validation", iv)]
                        for i in ii
                    )

                model = classifier(best["params"]).fit(x[tr], y[tr])
                scores[va] = probability_like(model, x[va])
                pred[va] = (scores[va] >= 0.5).astype(int)
                joblib.dump(
                    dict(
                        model=model,
                        training_ids=[rows[i]["image_id"] for i in tr],
                        params=best["params"],
                    ),
                    OUT / f"{name}_fold{f}.joblib",
                )
                save(OUT / f"{name}_fold{f}_search.json", search)
                details.append(
                    dict(
                        fold=f,
                        training_count=len(tr),
                        validation_groups=len({rows[i][key] for i in va}),
                        selected=best,
                        **metrics(y[va], pred[va]),
                    )
                )

            # Fold -1 marks singleton-family images reserved for training.
            ok = folds >= 0
            result = dict(
                pooled=metrics(y[ok], pred[ok]),
                folds=details,
                fold_mean={
                    k: float(np.mean([d[k] for d in details]))
                    for k in ["accuracy", "precision", "recall", "f1"]
                },
                fold_sample_std={
                    k: float(np.std([d[k] for d in details], ddof=1))
                    for k in ["accuracy", "precision", "recall", "f1"]
                },
            )
            results[name] = result
            csvsave(
                OUT / f"{name}_validation_predictions.csv",
                [
                    dict(
                        image_id=r["image_id"],
                        true_label=int(y[i]),
                        predicted_label=int(pred[i]),
                        counterfeit_score=float(scores[i]),
                        fold=int(folds[i]),
                        group=r[key],
                    )
                    for i, r in enumerate(rows)
                    if ok[i]
                ],
            )
            print(name, json.dumps(result["pooled"]), flush=True)

        # Refit a classifier for batch prediction using all development images.
        best, search, splits = select(
            x, y, rows, np.arange(len(rows)), "group", protocol["grid"], SEED + 10
        )
        final = classifier(best["params"]).fit(x, y)
        joblib.dump(final, OUT / "classifier.joblib")
        save(
            OUT / "final_selection.json",
            dict(
                chosen=best,
                search=search,
                warning="Full-development selection score is not independent test accuracy.",
            ),
        )
    csvsave(OUT / "inner_assignments.csv", inner_records)
    save(OUT / "metrics.json", results)
    save(
        OUT / "provenance.json",
        dict(
            python=sys.version,
            platform=platform.platform(),
            source_sha256=sha(__file__),
            features=meta,
            classifier_sha256=sha(OUT / "classifier.joblib"),
        ),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    for name, result in results.items():
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(
            np.asarray(result["pooled"]["confusion_matrix"]),
            display_labels=["Authentic (0)", "Counterfeit (1)"],
        ).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name}: grouped held-out images (n={result['pooled']['sample_count']})")
        fig.tight_layout()
        fig.savefig(OUT / f"{name}_confusion_matrix.png", dpi=160)
        plt.close(fig)


def task1_feature(path, model, dev):
    values = feature(path, model, dev)
    return values / np.sqrt(values.size)


def train_task1(args):
    from improve.baseline import train_baseline

    train_baseline(args.output_dir)


def predict(args):
    paths = images(args.input)
    dev = device(args.device)
    rows = []
    if paths:
        model = encoder(dev)
        if args.legacy:
            clf = joblib.load(OUT / "classifier.joblib")
            extract_feature = feature
        else:
            clf = joblib.load(TASK1_OUT / "classifier.joblib")["model"]
            extract_feature = task1_feature
        for i, p in enumerate(paths):
            values = extract_feature(p, model, dev)
            label = int(clf.predict(values.reshape(1, -1))[0])
            rows.append(
                dict(image_id=p.relative_to(Path(args.input)).as_posix(), predicted_label=label)
            )
            if i % 20 == 0:
                print(f"Predicted {i+1}/{len(paths)}", flush=True)
    csvsave(args.output, rows, ["image_id", "predicted_label"])
    print(f"Wrote exactly {len(rows)} predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    current = subs.add_parser("train", help="train and evaluate the Task 1 whole-chip baseline")
    current.add_argument("--output-dir", type=Path, default=TASK1_OUT)
    current.set_defaults(func=train_task1)
    for name, fn in [("prepare", prepare), ("extract", extract), ("legacy-train", train)]:
        p = subs.add_parser(name)
        p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
        p.set_defaults(func=fn)
    p = subs.add_parser("predict", help="predict with the Task 1 whole-chip baseline")
    p.add_argument("--legacy", action="store_true", help="use the earlier archived classifier")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="predictions.csv")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.set_defaults(func=predict)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
