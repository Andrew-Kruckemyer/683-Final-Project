"""Train and evaluate the official whole-chip ResNet50 Task 1 baseline."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import detect as data_io
from improve import evaluate

OUT = data_io.TASK1_OUT


def save_confusion_matrix(matrix, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ConfusionMatrixDisplay(
        np.asarray(matrix), display_labels=["Authentic (0)", "Counterfeit (1)"]
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Task 1 whole-chip baseline")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def train_baseline(output):
    rows, paths, _ = evaluate.data()
    features = evaluate.features(["resnet"], paths, "larger")
    labels = np.array([int(row["label"]) for row in rows])
    groups = np.array([row["group"] for row in rows])
    splits = evaluate.primary_fold_splits(rows)

    results = {}
    predictions = []
    with threadpool_limits(limits=2):
        models, settings = evaluate.fit_primary_models(features, labels, splits)
        for fold, (_, validation, _) in splits.items():
            model = models[fold]
            values = model.predict(features[validation])
            scores = model.predict_proba(features[validation])[:, 1]
            results[fold] = evaluate.metrics(labels[validation], values)
            for index, label, score in zip(validation, values, scores, strict=True):
                row = rows[index]
                predictions.append(
                    {
                        "image_id": row["image_id"],
                        "true_label": int(labels[index]),
                        "predicted_label": int(label),
                        "counterfeit_score": float(score),
                        "fold": fold,
                        "group": row["group"],
                    }
                )
        # This refit is used for predictions after the held-out evaluation.
        final_C = evaluate.pick_C(features, labels, groups)
        final_model = evaluate.model(final_C).fit(features, labels)

    predictions.sort(key=lambda row: row["image_id"])
    pooled = evaluate.metrics(
        [row["true_label"] for row in predictions],
        [row["predicted_label"] for row in predictions],
    )
    config = {
        "assignments_sha256": data_io.sha(data_io.OUT / "assignments.csv"),
        "inner_assignments_sha256": data_io.sha(data_io.OUT / "inner_assignments.csv"),
        "selection": "Balanced accuracy on saved Task 1 primary inner folds",
        "selected_C_by_outer_fold": settings,
        "refit_C": final_C,
        "refit_training_images": len(labels),
    }
    data_io.save(output / "config.json", config)
    data_io.save(output / "metrics.json", {"pooled": pooled, "folds": results})
    data_io.csvsave(output / "validation_predictions.csv", predictions)
    joblib.dump(
        {"model": final_model, "blocks": ["resnet"], "C": final_C, "n_train": len(labels)},
        output / "classifier.joblib",
        compress=3,
    )
    save_confusion_matrix(pooled["confusion"], output / "confusion_matrix.png")
    print(f"Held-out accuracy {pooled['accuracy']:.2%} on {pooled['n']} images.")
    print(f"Saved baseline classifier with C={final_C:g} to {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    train_baseline(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
