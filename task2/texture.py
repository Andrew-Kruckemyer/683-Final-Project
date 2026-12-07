"""Evaluate and run the Task 2 ResNet50 and surface-texture classifier."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from threadpoolctl import threadpool_limits

import detect as baseline


RESULTS = baseline.ROOT / "task2" / "artifacts"
RESNET_DIM = 4096
PATCH_SIZE = 256
PATCH_CENTERS = (0.25, 0.50, 0.75)
LBP_RADII = (1, 3, 7)
GRADIENT_SIGMAS = (1.0, 3.0)
ORIENTATION_BINS = 9
TEXTURE_DIM = 10 * len(LBP_RADII) + ORIENTATION_BINS * len(GRADIENT_SIGMAS)
TEXTURE_WEIGHTS = (0.25, 0.50, 1.0)
# Each evaluation names the grouping and fold columns in the Task 1 assignments.
EVALUATIONS = (
    ("primary", "group", "fold"),
    ("cohort", "cohort", "cohort_fold"),
)
METRICS = ("accuracy", "precision", "recall", "f1", "balanced_accuracy")


def local_binary_histogram(patch, radius):
    """Count uniform local binary patterns by number of brighter neighbors."""
    height, width = patch.shape
    center_pixels = patch[radius:height - radius, radius:width - radius]
    diagonal_offset = round(radius / math.sqrt(2))
    neighbor_offsets = (
        (0, radius),
        (diagonal_offset, diagonal_offset),
        (radius, 0),
        (diagonal_offset, -diagonal_offset),
        (0, -radius),
        (-diagonal_offset, -diagonal_offset),
        (-radius, 0),
        (-diagonal_offset, diagonal_offset),
    )
    neighbor_comparisons = [
        patch[
            radius + dy : height - radius + dy,
            radius + dx : width - radius + dx,
        ] >= center_pixels
        for dy, dx in neighbor_offsets
    ]
    # Compare neighboring bits around the full circle, including the last-to-first pair.
    bit_transitions = sum(
        (current_bit != next_bit).astype(np.uint8)
        for current_bit, next_bit in zip(
            neighbor_comparisons, neighbor_comparisons[1:] + neighbor_comparisons[:1]
        )
    )
    # Bin 9 collects patterns with more than two bit changes.
    codes = np.where(bit_transitions <= 2, np.sum(neighbor_comparisons, axis=0), 9)
    return np.bincount(codes.ravel(), minlength=10) / codes.size


def gradient_histogram(patch, sigma):
    """Measure dominant gradient directions while normalizing overall strength."""
    vertical_gradient, horizontal_gradient = np.gradient(gaussian_filter(patch, sigma))
    angles = np.mod(np.arctan2(vertical_gradient, horizontal_gradient), np.pi)
    bins = np.minimum(
        (angles * (ORIENTATION_BINS / np.pi)).astype(int),
        ORIENTATION_BINS - 1,
    )
    weighted_counts = np.bincount(
        bins.ravel(),
        weights=np.hypot(vertical_gradient, horizontal_gradient).ravel(),
        minlength=ORIENTATION_BINS,
    )
    total = weighted_counts.sum()
    return weighted_counts / total if total else weighted_counts


def texture_feature(path):
    chip, _ = baseline.crop(baseline.rgb(path))
    width, height = chip.size
    patch_side = max(1, min(PATCH_SIZE, min(width, height) // 4))
    minimum_patch_side = 2 * max(LBP_RADII) + 3
    patch_histograms = []

    # Sample a 3-by-3 grid at native resolution within the estimated chip crop.
    for x_fraction in PATCH_CENTERS:
        for y_fraction in PATCH_CENTERS:
            left = min(width - patch_side, max(0, round(width * x_fraction - patch_side / 2)))
            top = min(height - patch_side, max(0, round(height * y_fraction - patch_side / 2)))
            region = chip.crop((left, top, left + patch_side, top + patch_side))
            patch = np.asarray(region.convert("L"), dtype=np.float32) / 255
            if patch_side < minimum_patch_side:
                patch = np.pad(
                    patch, ((0, minimum_patch_side - patch_side),) * 2, mode="edge"
                )
            patch_histograms.append(
                np.concatenate([
                    *(local_binary_histogram(patch, radius) for radius in LBP_RADII),
                    *(gradient_histogram(patch, sigma) for sigma in GRADIENT_SIGMAS),
                ])
            )

    # Average the nine descriptors so each image contributes one feature vector.
    return np.mean(patch_histograms, axis=0).astype(np.float32)


def classifier(params):
    """Use the Task 1 head and balance the two blocks before fitting it."""
    scaler = StandardScaler if params["scaling"] == "standard" else Normalizer
    texture_weight = params["texture_weight"]
    if scaler is StandardScaler:
        # Equal per-column variance would otherwise favor the 4,096-column block.
        texture_weight *= math.sqrt(RESNET_DIM / TEXTURE_DIM)
    preprocessor = ColumnTransformer(
        [
            ("resnet", scaler(), slice(0, RESNET_DIM)),
            ("texture", scaler(), slice(RESNET_DIM, RESNET_DIM + TEXTURE_DIM)),
        ],
        transformer_weights={"texture": texture_weight},
    )
    head = baseline.classifier(params).steps[-1][1]
    return make_pipeline(preprocessor, head)


def select(features, labels, splits, grid):
    scored_indices = np.concatenate([indices for _, indices in splits])
    search = []
    for params in grid:
        predictions = np.full(len(labels), -1)
        for train_indices, validation_indices in splits:
            model = classifier(params).fit(features[train_indices], labels[train_indices])
            predictions[validation_indices] = model.predict(features[validation_indices])
        search.append(
            {
                "params": params,
                "metrics": baseline.metrics(
                    labels[scored_indices], predictions[scored_indices]
                ),
            }
        )

    best = max(
        search,
        key=lambda row: tuple(
            row["metrics"][key] for key in ("accuracy", "balanced_accuracy", "f1")
        ),
    )
    return best, search


def saved_inner_splits(records, evaluation, fold, rows, groups, outer_train):
    split_indices = defaultdict(list)
    index_by_image_id = {row["image_id"]: i for i, row in enumerate(rows)}
    for record in records:
        if record["evaluation"] == evaluation and int(record["outer_fold"]) == fold:
            index = index_by_image_id[record["image_id"]]
            split_indices[int(record["inner_fold"]), record["role"]].append(index)

    splits = []
    for inner_fold in range(2):
        train_indices = np.array(split_indices[inner_fold, "train"], dtype=int)
        validation_indices = np.array(split_indices[inner_fold, "validation"], dtype=int)
        fold_members = np.sort(np.concatenate((train_indices, validation_indices)))
        if (
            not np.array_equal(fold_members, outer_train)
            or set(groups[train_indices]) & set(groups[validation_indices])
        ):
            raise ValueError(f"Invalid saved inner split {evaluation} {fold}/{inner_fold}")
        splits.append((train_indices, validation_indices))
    if set(splits[0][1]) & set(splits[1][1]):
        raise ValueError(f"Repeated inner validation images for {evaluation} fold {fold}")
    return splits


def load_features(rows, protocol, choice):
    cached_path = baseline.OUT / "features.npy"
    feature_metadata = baseline.read(baseline.OUT / "features_metadata.json")
    image_ids = [row["image_id"] for row in rows]
    if (
        feature_metadata["image_ids"] != image_ids
        or feature_metadata["assignments_sha256"] != protocol["assignments_sha256"]
        or feature_metadata["config_sha256"] != protocol["config_sha256"]
    ):
        raise ValueError("Task 1 ResNet feature metadata does not match the frozen protocol")

    encoder = None
    if (
        cached_path.exists()
        and baseline.sha(cached_path) == feature_metadata["features_sha256"]
    ):
        resnet_features = np.load(cached_path)
        feature_source = f"Task 1 feature cache ({feature_metadata['device']})"
        print("Using the original Task 1 ResNet features.", flush=True)
    else:
        device = baseline.device(choice)
        encoder = baseline.encoder(device)
        weights_path = baseline.OUT / "resnet50-11ad3fa6.pth"
        if baseline.sha(weights_path) != feature_metadata["encoder_sha256"]:
            raise ValueError("ResNet weights differ from the Task 1 weights")
        feature_source = f"regenerated ({device})"
        resnet_features = np.empty((len(rows), RESNET_DIM), dtype=np.float32)

    texture_features = np.empty((len(rows), TEXTURE_DIM), dtype=np.float32)
    for index, row in enumerate(rows):
        path = baseline.ROOT / row["path"]
        if encoder is not None:
            resnet_features[index] = baseline.feature(path, encoder, device)
        texture_features[index] = texture_feature(path)
        if (index + 1) % 20 == 0 or index + 1 == len(rows):
            print(f"Extracted features for {index + 1}/{len(rows)} images.", flush=True)
    return (
        np.concatenate((resnet_features, texture_features), axis=1),
        feature_source,
        feature_metadata["encoder_sha256"],
    )


def evaluate_split(name, key, fold_key, rows, labels, features, grid, inner, out):
    groups = np.array([row[key] for row in rows])
    chips = np.array([row["chip"] for row in rows])
    folds = np.array([int(row[fold_key]) for row in rows])
    # A fold of -1 marks images reserved for training.
    eligible = np.flatnonzero(folds >= 0)

    task1_rows = baseline.csvread(baseline.OUT / f"{name}_validation_predictions.csv")
    task1_by_image_id = {row["image_id"]: row for row in task1_rows}
    if (
        len(task1_rows) != len(task1_by_image_id)
        or set(task1_by_image_id) != {rows[index]["image_id"] for index in eligible}
    ):
        raise ValueError(f"Task 1 and Task 2 validation images differ for {name}")

    predicted = np.full(len(labels), -1)
    scores = np.full(len(labels), np.nan)
    fold_metrics = []
    searches = {}
    for fold in sorted(set(folds[eligible])):
        train_indices = np.flatnonzero(folds != fold)
        validation_indices = np.flatnonzero(folds == fold)
        if (
            set(groups[train_indices]) & set(groups[validation_indices])
            or set(chips[train_indices]) & set(chips[validation_indices])
        ):
            raise ValueError(f"Leaking groups or chip views in {name} fold {fold}")
        splits = saved_inner_splits(inner, name, fold, rows, groups, train_indices)
        best, searches[str(fold)] = select(features, labels, splits, grid)
        model = classifier(best["params"]).fit(
            features[train_indices], labels[train_indices]
        )
        predicted[validation_indices] = model.predict(features[validation_indices])
        scores[validation_indices] = baseline.probability_like(
            model, features[validation_indices]
        )
        fold_metrics.append(
            {
                "fold": int(fold),
                "training_count": len(train_indices),
                "validation_groups": len(set(groups[validation_indices])),
                "selected": best,
                **baseline.metrics(labels[validation_indices], predicted[validation_indices]),
            }
        )
        print(f"{name} fold {fold}: accuracy {fold_metrics[-1]['accuracy']:.2%}", flush=True)

    # Compare predictions image by image to count corrected and newly introduced errors.
    paired_rows = []
    changes = defaultdict(lambda: {"fixed": 0, "regressed": 0})
    for index in eligible:
        image_id = rows[index]["image_id"]
        task1_prediction = task1_by_image_id[image_id]
        if (
            int(task1_prediction["true_label"]) != labels[index]
            or int(task1_prediction["fold"]) != folds[index]
            or task1_prediction["group"] != groups[index]
        ):
            raise ValueError(f"Task 1 reference metadata differs for {image_id}")
        task1_label = int(task1_prediction["predicted_label"])
        task2_label = int(predicted[index])
        fixed = task1_label != labels[index] and task2_label == labels[index]
        regressed = task1_label == labels[index] and task2_label != labels[index]
        changes[groups[index]]["fixed"] += int(fixed)
        changes[groups[index]]["regressed"] += int(regressed)
        paired_rows.append(
            {
                "image_id": image_id,
                "true_label": int(labels[index]),
                "predicted_label": task2_label,
                "counterfeit_score": float(scores[index]),
                "task1_predicted_label": task1_label,
                "fold": int(folds[index]),
                "group": groups[index],
                "view": rows[index]["view"],
            }
        )

    task1 = baseline.metrics(
        labels[eligible], [r["task1_predicted_label"] for r in paired_rows]
    )
    task2 = baseline.metrics(labels[eligible], predicted[eligible])
    saved_task1_metrics = baseline.read(baseline.OUT / "metrics.json")[name]["pooled"]
    if task1 != saved_task1_metrics:
        raise ValueError(f"Saved Task 1 metrics do not match its per-image predictions for {name}")

    baseline.csvsave(out / f"{name}_validation_predictions.csv", paired_rows)
    baseline.save(out / f"{name}_inner_search.json", searches)
    return {
        "task1": task1,
        "task2": task2,
        "delta": {metric: task2[metric] - task1[metric] for metric in METRICS},
        "task2_folds": fold_metrics,
        "task2_fold_accuracy_sample_std": float(
            np.std([row["accuracy"] for row in fold_metrics], ddof=1)
        ),
        "paired_changes": {
            "fixed": sum(group["fixed"] for group in changes.values()),
            "regressed": sum(group["regressed"] for group in changes.values()),
            "by_group": dict(changes),
        },
    }


def evaluate(args):
    rows, protocol = baseline.setup()
    inner_path = baseline.OUT / "inner_assignments.csv"
    inner_assignments = baseline.csvread(inner_path)
    grid = [
        {**params, "texture_weight": weight}
        for params in protocol["grid"]
        for weight in TEXTURE_WEIGHTS
    ]
    args.artifacts.mkdir(parents=True, exist_ok=True)
    baseline.save(
        args.artifacts / "config.json",
        {
            "task1_assignments_sha256": protocol["assignments_sha256"],
            "task1_inner_assignments_sha256": baseline.sha(inner_path),
            "task1_protocol_sha256": baseline.sha(baseline.OUT / "protocol.json"),
            "task2_source_sha256": baseline.sha(__file__),
            "patch_centers": PATCH_CENTERS,
            "maximum_patch_side": PATCH_SIZE,
            "lbp_radii": LBP_RADII,
            "gradient_sigmas": GRADIENT_SIGMAS,
            "orientation_bins": ORIENTATION_BINS,
            "texture_dimensions": TEXTURE_DIM,
            "texture_weights": TEXTURE_WEIGHTS,
            "selection": "Saved Task 1 inner folds; pooled accuracy, balanced accuracy, F1",
        },
    )

    features, feature_source, encoder_sha256 = load_features(rows, protocol, args.device)
    labels = np.array([int(row["label"]) for row in rows])
    report = {
        "positive_label": 1,
        "confusion_matrix_labels": [0, 1],
        "resnet_feature_source": feature_source,
        "evaluations": {},
    }
    with threadpool_limits(limits=2):
        for name, key, fold_key in EVALUATIONS:
            result = evaluate_split(
                name, key, fold_key, rows, labels, features, grid,
                inner_assignments, args.artifacts,
            )
            report["evaluations"][name] = result
            print(
                f"{name}: {result['task1']['accuracy']:.2%} -> "
                f"{result['task2']['accuracy']:.2%}",
                flush=True,
            )

        # Fit the deployment classifier on all development images after evaluation.
        refit_splits = baseline.inner_splits(
            rows, np.arange(len(rows)), "group", baseline.SEED + 10
        )
        best, search = select(features, labels, refit_splits, grid)
        model = classifier(best["params"]).fit(features, labels)
    joblib.dump(
        {"model": model, "encoder_sha256": encoder_sha256},
        args.artifacts / "classifier.joblib",
        compress=3,
    )
    baseline.save(args.artifacts / "final_selection.json", {"chosen": best, "search": search})
    baseline.save(args.artifacts / "metrics.json", report)


def predict(args):
    paths = baseline.images(args.input)
    rows = []
    if paths:
        checkpoint = joblib.load(args.artifacts / "classifier.joblib")
        device = baseline.device(args.device)
        encoder = baseline.encoder(device)
        if baseline.sha(baseline.OUT / "resnet50-11ad3fa6.pth") != checkpoint["encoder_sha256"]:
            raise ValueError("ResNet weights do not match the saved Task 2 classifier")
        for path in paths:
            features = np.concatenate(
                (baseline.feature(path, encoder, device), texture_feature(path))
            )
            label = int(checkpoint["model"].predict(features.reshape(1, -1))[0])
            rows.append(
                {
                    "image_id": path.relative_to(args.input).as_posix(),
                    "predicted_label": label,
                }
            )
    baseline.csvsave(args.output, rows, ["image_id", "predicted_label"])
    print(f"Wrote {len(rows)} predictions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, run in (("evaluate", evaluate), ("predict", predict)):
        command = commands.add_parser(name)
        command.add_argument("--artifacts", type=Path, default=RESULTS)
        command.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
        command.set_defaults(run=run)
        if name == "predict":
            command.add_argument("--input", required=True, type=Path)
            command.add_argument("--output", default="predictions.csv", type=Path)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
