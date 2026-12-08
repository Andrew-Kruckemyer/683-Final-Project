"""Evaluate Task 2 detection under controlled brightness changes."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from threadpoolctl import threadpool_limits

import detect as baseline
from task2 import texture as task2


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "artifacts"
BRIGHTNESS_LEVELS = (
    ("dim", 0.75),
    ("original", 1.0),
    ("bright", 1.25),
)
EVALUATIONS = task2.EVALUATIONS
METRICS = ("accuracy", "precision", "recall", "f1", "balanced_accuracy")


def resnet_feature(image, model, device):
    import torch

    chip, _ = baseline.crop(image)
    side = max(chip.size)
    square = Image.new("RGB", (side, side), "white")
    square.paste(chip, ((side - chip.width) // 2, (side - chip.height) // 2))
    pixels = np.asarray(
        square.resize((448, 448), Image.Resampling.BICUBIC), dtype=np.float32
    ) / 255
    pixels = (pixels - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    with torch.inference_mode():
        values = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        for layer in (
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
        ):
            values = layer(values)
        return torch.cat(
            (values.mean((2, 3)), values.std((2, 3), unbiased=False)), dim=1
        ).cpu().numpy()[0]


def texture_feature(image):
    chip, _ = baseline.crop(image)
    width, height = chip.size
    patch_side = max(1, min(task2.PATCH_SIZE, min(width, height) // 4))
    minimum_patch_side = 2 * max(task2.LBP_RADII) + 3
    histograms = []

    for x_fraction in task2.PATCH_CENTERS:
        for y_fraction in task2.PATCH_CENTERS:
            left = min(width - patch_side, max(0, round(width * x_fraction - patch_side / 2)))
            top = min(height - patch_side, max(0, round(height * y_fraction - patch_side / 2)))
            region = chip.crop((left, top, left + patch_side, top + patch_side))
            patch = np.asarray(region.convert("L"), dtype=np.float32) / 255
            if patch_side < minimum_patch_side:
                patch = np.pad(
                    patch, ((0, minimum_patch_side - patch_side),) * 2, mode="edge"
                )
            histograms.append(
                np.concatenate(
                    [
                        *(
                            task2.local_binary_histogram(patch, radius)
                            for radius in task2.LBP_RADII
                        ),
                        *(
                            task2.gradient_histogram(patch, sigma)
                            for sigma in task2.GRADIENT_SIGMAS
                        ),
                    ]
                )
            )
    return np.mean(histograms, axis=0).astype(np.float32)


def transformed_features(rows, indices, model, device):
    result = {}
    for level, factor in BRIGHTNESS_LEVELS:
        if level == "original":
            continue
        values = {}
        enhancer = ImageEnhance.Brightness
        for index in indices:
            row = rows[index]
            image = baseline.rgb(baseline.ROOT / row["path"])
            adjusted = enhancer(image).enhance(factor)
            values[index] = np.concatenate(
                (
                    resnet_feature(adjusted, model, device),
                    texture_feature(adjusted),
                )
            )
        result[level] = values
        print(f"Extracted {level} brightness features for {len(values)} images.", flush=True)
    return result


def selected_params(evaluation, fold):
    path = task2.RESULTS / f"{evaluation}_inner_search.json"
    searches = baseline.read(path)
    candidates = searches.get(str(fold))
    if not candidates:
        raise ValueError(f"No saved Task 2 search results for {evaluation} fold {fold}: {path}")
    best = max(
        candidates,
        key=lambda row: tuple(
            row["metrics"][metric] for metric in ("accuracy", "balanced_accuracy", "f1")
        ),
    )
    return best["params"]


def evaluate_split(name, group_key, fold_key, rows, labels, original, changed):
    groups = np.array([row[group_key] for row in rows])
    chips = np.array([row["chip"] for row in rows])
    folds = np.array([int(row[fold_key]) for row in rows])
    eligible = np.flatnonzero(folds >= 0)
    predictions = {
        level: np.full(len(rows), -1, dtype=int)
        for level, _ in BRIGHTNESS_LEVELS
    }

    for fold in sorted(set(folds[eligible])):
        training = np.flatnonzero(folds != fold)
        validation = np.flatnonzero(folds == fold)
        if set(groups[training]) & set(groups[validation]):
            raise ValueError(f"Group leakage in {name} fold {fold}")
        if set(chips[training]) & set(chips[validation]):
            raise ValueError(f"Chip-view leakage in {name} fold {fold}")

        model = task2.classifier(selected_params(name, fold))
        model.fit(original[training], labels[training])
        predictions["original"][validation] = model.predict(original[validation])
        for level, _ in BRIGHTNESS_LEVELS:
            if level != "original":
                test = np.stack([changed[level][index] for index in validation])
                predictions[level][validation] = model.predict(test)
        print(f"{name} fold {fold}: evaluated {len(validation)} held-out images.", flush=True)

    saved_predictions = baseline.csvread(
        task2.RESULTS / f"{name}_validation_predictions.csv"
    )
    saved_lookup = {row["image_id"]: int(row["predicted_label"]) for row in saved_predictions}
    for index in eligible:
        if predictions["original"][index] != saved_lookup[rows[index]["image_id"]]:
            raise ValueError(
                f"Recreated Task 2 reference prediction differs for {rows[index]['image_id']}"
            )

    condition_metrics = {}
    prediction_rows = []
    for level, factor in BRIGHTNESS_LEVELS:
        condition_metrics[level] = baseline.metrics(
            labels[eligible], predictions[level][eligible]
        )
        for index in eligible:
            prediction_rows.append(
                {
                    "image_id": rows[index]["image_id"],
                    "true_label": int(labels[index]),
                    "predicted_label": int(predictions[level][index]),
                    "brightness_level": level,
                    "brightness_factor": factor,
                    "fold": int(folds[index]),
                    "group": groups[index],
                }
            )
    deltas = {
        level: {
            metric: condition_metrics[level][metric] - condition_metrics["original"][metric]
            for metric in METRICS
        }
        for level, _ in BRIGHTNESS_LEVELS
    }
    return condition_metrics, deltas, prediction_rows


def save_graph(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(EVALUATIONS), figsize=(11, 4.5), sharey=True)
    for axis, (name, _, _) in zip(axes, EVALUATIONS):
        metrics = report["evaluations"][name]["metrics"]
        x = np.arange(len(BRIGHTNESS_LEVELS))
        for metric, label, marker in (
            ("accuracy", "Accuracy", "o"),
            ("recall", "Counterfeit recall", "s"),
        ):
            axis.plot(
                x,
                [metrics[level][metric] for level, _ in BRIGHTNESS_LEVELS],
                marker=marker,
                label=label,
            )
        axis.set_title(f"{name.title()} split")
        axis.set_xticks(
            x,
            [f"{level.title()}\n({factor:.2f}x)" for level, factor in BRIGHTNESS_LEVELS],
        )
        axis.set_ylim(0, 1.05)
        axis.grid(axis="y", alpha=0.3)
        axis.set_ylabel("Score")
    axes[-1].legend(loc="best")
    figure.suptitle("Task 2 detection performance under brightness changes")
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def evaluate(args):
    rows, protocol = baseline.setup()
    inner_path = baseline.OUT / "inner_assignments.csv"
    if not inner_path.exists():
        raise FileNotFoundError(f"Task 1 inner split assignments are required: {inner_path}")
    inner = baseline.csvread(inner_path)
    features, feature_source, encoder_sha256 = task2.load_features(
        rows, protocol, args.device
    )

    eligible_by_evaluation = {}
    for name, _, fold_key in EVALUATIONS:
        eligible_by_evaluation[name] = {
            index for index, row in enumerate(rows) if int(row[fold_key]) >= 0
        }
    validation_indices = set.union(*eligible_by_evaluation.values())
    if any(indices != validation_indices for indices in eligible_by_evaluation.values()):
        raise ValueError("Task 2 evaluation splits do not cover the same validation images")

    weights_path = baseline.OUT / "resnet50-11ad3fa6.pth"
    metadata = baseline.read(baseline.OUT / "features_metadata.json")
    if baseline.sha(weights_path) != encoder_sha256 or encoder_sha256 != metadata["encoder_sha256"]:
        raise ValueError("ResNet weights do not match the Task 1/Task 2 feature metadata")
    device = baseline.device(args.device)
    encoder = baseline.encoder(device)
    changed = transformed_features(rows, sorted(validation_indices), encoder, device)
    labels = np.array([int(row["label"]) for row in rows])

    args.artifacts.mkdir(parents=True, exist_ok=True)
    report = {
        "positive_label": 1,
        "brightness_factors": {level: factor for level, factor in BRIGHTNESS_LEVELS},
        "resnet_feature_source": feature_source,
        "evaluations": {},
    }
    with threadpool_limits(limits=2):
        for name, group_key, fold_key in EVALUATIONS:
            metrics, deltas, prediction_rows = evaluate_split(
                name, group_key, fold_key, rows, labels, features, changed
            )
            report["evaluations"][name] = {
                "sample_count": len(eligible_by_evaluation[name]),
                "metrics": metrics,
                "delta_from_original": deltas,
            }
            baseline.csvsave(
                args.artifacts / f"{name}_predictions.csv",
                prediction_rows,
            )
            for level, _ in BRIGHTNESS_LEVELS:
                print(
                    f"{name} {level}: accuracy={metrics[level]['accuracy']:.2%}, "
                    f"counterfeit recall={metrics[level]['recall']:.2%}",
                    flush=True,
                )

    baseline.save(args.artifacts / "metrics.json", report)
    baseline.save(
        args.artifacts / "config.json",
        {
            "task1_assignments_sha256": protocol["assignments_sha256"],
            "task1_inner_assignments_sha256": baseline.sha(inner_path),
            "task2_source_sha256": baseline.sha(Path(task2.__file__)),
            "brightness_factors": report["brightness_factors"],
            "method": (
                "Use Task 2 fold-specific inner-search selections; train on original "
                "outer-training images and evaluate original and brightness-adjusted "
                "outer-validation images."
            ),
        },
    )
    save_graph(report, args.artifacts / "task3_brightness_performance.png")
    print(f"Saved Task 3 metrics and graph to {args.artifacts}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    evaluate_command = commands.add_parser("evaluate")
    evaluate_command.add_argument("--artifacts", type=Path, default=RESULTS)
    evaluate_command.add_argument(
        "--device", choices=["auto", "cpu", "mps", "cuda"], default="auto"
    )
    evaluate_command.set_defaults(run=evaluate)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
