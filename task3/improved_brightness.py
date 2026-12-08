"""Measure brightness sensitivity of the Task 2 whole-chip and tiled ResNet50."""

import numpy as np
from PIL import ImageEnhance
from threadpoolctl import threadpool_limits

import detect as baseline
from improve import evaluate as extension
from improve.features import ResNet, extract_crop

OUT = baseline.ROOT / "task3" / "artifacts" / "improved"
FACTORS = {"Dim (0.10x)": 0.10, "Original (1.00x)": 1.00, "Bright (2.00x)": 2.00}
ORIGINAL = "Original (1.00x)"


def features_at(paths, factor, net):
    """Change brightness before localization, then extract both feature blocks."""
    values = []
    for index, path in enumerate(paths, start=1):
        changed = ImageEnhance.Brightness(baseline.rgb(path)).enhance(factor)
        chip, _ = baseline.crop(changed)
        whole = extract_crop(chip, net, tiled=False)
        tiled = extract_crop(chip, net, tiled=True)
        values.append(
            np.concatenate((whole / np.sqrt(whole.size), tiled / np.sqrt(tiled.size)))
        )
        if index % 25 == 0 or index == len(paths):
            print(
                f"Brightness {factor:.2f}x: extracted {index}/{len(paths)} images.", flush=True
            )
    return np.stack(values)


def save_graph(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    conditions = list(FACTORS)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for key, title, color, marker in (
        ("accuracy", "Accuracy", "#007C72", "o"),
        ("recall", "Counterfeit recall", "#315B9C", "s"),
    ):
        values = [results[name][key] for name in conditions]
        ax.plot(conditions, values, label=title, color=color, marker=marker, lw=2)
        for index, value in enumerate(values):
            ax.annotate(
                f"{value:.2%}",
                (index, value),
                xytext=(0, 8 if key == "recall" else -16),
                textcoords="offset points",
                ha="center",
                color=color,
                fontsize=9,
            )
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Held-out performance")
    ax.set_title("Brightness sensitivity of the tiled ResNet50")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower center", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    rows, protocol = baseline.setup()
    paths = [baseline.ROOT / row["path"] for row in rows]
    labels = np.array([int(row["label"]) for row in rows])
    folds = np.array([int(row["fold"]) for row in rows])
    held_out = np.flatnonzero(folds >= 0)
    held_out_paths = [paths[index] for index in held_out]
    inner_path = baseline.OUT / "inner_assignments.csv"
    original_features = extension.features(extension.FINAL_BLOCKS, paths, "larger")
    splits = extension.primary_fold_splits(rows)
    with threadpool_limits(limits=2):
        models, settings = extension.fit_primary_models(original_features, labels, splits)

    def score(features):
        predictions = np.empty(len(held_out), dtype=int)
        for fold, model in models.items():
            selected = folds[held_out] == fold
            predictions[selected] = model.predict(features[selected])
        return extension.metrics(labels[held_out], predictions)

    # Verify the reference condition before extracting the perturbed images.
    reference = score(original_features[held_out])
    print(
        f"Original (1.00x): {reference['accuracy']:.2%} accuracy, C by fold {settings}.",
        flush=True,
    )
    net = ResNet("cpu")
    results = {}
    for name, factor in FACTORS.items():
        results[name] = (
            reference if name == ORIGINAL else score(features_at(held_out_paths, factor, net))
        )
        result = results[name]
        print(
            f"{name}: {result['accuracy']:.2%} accuracy, {result['recall']:.2%} recall",
            flush=True,
        )

    baseline.save(OUT / "metrics.json", results)
    baseline.save(
        OUT / "config.json",
        {
            "assignments_sha256": protocol["assignments_sha256"],
            "inner_assignments_sha256": baseline.sha(inner_path),
            "selection": "Balanced accuracy on saved Task 1 primary inner folds",
            "selected_C_by_outer_fold": settings,
            "brightness_factors": FACTORS,
        },
    )
    save_graph(results, OUT / "brightness_performance.png")


if __name__ == "__main__":
    main()
