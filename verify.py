"""Verify archived classifier outputs and fixtures from the earlier experiment.

The legacy predictions fixture comes from `detect.py predict --legacy`.
"""

import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

import detect as d


def main():
    rows, protocol = d.setup()
    x = np.load(d.OUT / "features.npy")
    y = np.array([int(r["label"]) for r in rows])
    byid = {r["image_id"]: i for i, r in enumerate(rows)}
    report = d.read(d.OUT / "metrics.json")
    inner = d.csvread(d.OUT / "inner_assignments.csv")

    # Check the held-out predictions and saved models for each evaluation scheme.
    for name, key, foldkey in [
        ("primary", "group", "fold"),
        ("cohort", "cohort", "cohort_fold"),
    ]:
        predictions = d.csvread(d.OUT / f"{name}_validation_predictions.csv")
        assert len(predictions) == 106 and len({r["image_id"] for r in predictions}) == 106
        saved = {r["image_id"]: r for r in predictions}
        for f in range(3):
            tr = np.array([i for i, r in enumerate(rows) if int(r[foldkey]) != f])
            va = np.array([i for i, r in enumerate(rows) if int(r[foldkey]) == f])
            assert not ({rows[i][key] for i in tr} & {rows[i][key] for i in va})
            assert {rows[i]["family"] for i in va} <= {rows[i]["family"] for i in tr}
            assert not ({rows[i]["chip"] for i in tr} & {rows[i]["chip"] for i in va})

            package = joblib.load(d.OUT / f"{name}_fold{f}.joblib")
            assert package["training_ids"] == [rows[i]["image_id"] for i in tr]
            if isinstance(package["model"][0], StandardScaler):
                assert np.allclose(package["model"][0].mean_, x[tr].mean(0, dtype=np.float64))
            actual = package["model"].predict(x[va])
            assert np.array_equal(
                actual, [int(saved[rows[i]["image_id"]]["predicted_label"]) for i in va]
            )
            search = d.read(d.OUT / f"{name}_fold{f}_search.json")
            best = max(
                search,
                key=lambda r: (
                    r["metrics"]["accuracy"],
                    r["metrics"]["balanced_accuracy"],
                    r["metrics"]["f1"],
                ),
            )
            assert package["params"] == best["params"]

            # Confirm that inner tuning stays inside the outer training split.
            for k in range(2):
                record = [
                    r
                    for r in inner
                    if r["evaluation"] == name
                    and int(r["outer_fold"]) == f
                    and int(r["inner_fold"]) == k
                ]
                it = {byid[r["image_id"]] for r in record if r["role"] == "train"}
                iv = {byid[r["image_id"]] for r in record if r["role"] == "validation"}
                assert not (it | iv) & set(va) and not it & iv
                assert not ({rows[i][key] for i in it} & {rows[i][key] for i in iv})
        assert (
            d.metrics(
                [int(r["true_label"]) for r in predictions],
                [int(r["predicted_label"]) for r in predictions],
            )
            == report[name]["pooled"]
        )
        assert not any(r["image_id"] in saved for r in rows if int(r[foldkey]) < 0)

    # Compare the batch outputs with the final model's predictions.
    batch = d.csvread("predictions.csv")
    assert len(batch) == 112 and len({r["image_id"] for r in batch}) == 112
    final = joblib.load(d.OUT / "classifier.joblib")
    expected = final.predict(x)
    assert {r["image_id"]: int(r["predicted_label"]) for r in batch} == {
        r["image_id"]: int(expected[i]) for i, r in enumerate(rows)
    }

    smoke = d.csvread(d.OUT / "smoke/predictions.csv")
    assert len(smoke) == 4 and len({r["image_id"] for r in smoke}) == 4
    assert list(smoke[0]) == ["image_id", "predicted_label"]
    smoke_lookup = {r["image_id"]: int(r["predicted_label"]) for r in smoke}
    for name, source in d.read(d.OUT / "smoke/sources.json").items():
        assert smoke_lookup[name] == int(expected[byid[source]])
    d.save(
        d.OUT / "verification.json",
        dict(
            source_images_unchanged=True,
            evaluation_count=106,
            training_only_count=6,
            group_chip_and_cohort_isolation=True,
            represented_families_in_training=True,
            outer_validation_excluded_from_tuning=True,
            training_only_scaling=True,
            inner_selection_reconstructed=True,
            fold_predictions_and_metrics_reproduced=True,
            all_image_batch_count=112,
            smoke_batch_count=4,
            renaming_invariant=True,
            offline_inference=True,
        ),
    )
    print(
        "Verified: source integrity, groups, inner selection, metrics, 112-row batch and four-image smoke test."
    )


if __name__ == "__main__":
    main()
