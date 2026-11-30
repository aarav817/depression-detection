"""Train the gradient-boosted model and evaluate its frozen test output.

Run: python src/train.py
Uses the original train/validation/test assignments and 68 AU features.
"""

import hashlib
import platform
from importlib.metadata import version
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

if __package__:
    from .dataset import FEATURE_COLUMNS, load_data
    from .evaluate import binary_metrics, select_threshold
else:
    from dataset import FEATURE_COLUMNS, load_data
    from evaluate import binary_metrics, select_threshold


PROJECT = Path(__file__).resolve().parents[1]
SEED = 42
# Fixed before looking at gradient-boosted-tree test results; ties prefer the first.
CANDIDATES = [
    {"max_leaf_nodes": 7},
    {"max_leaf_nodes": 15},
    {"max_leaf_nodes": 31},
]


def fit_gradient_boosting(train, validation, max_iter=200):
    best_model, best_parameters, best_ap = None, None, -1.0
    candidates = []
    for parameters in CANDIDATES:
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("classifier", HistGradientBoostingClassifier(
                max_iter=max_iter, learning_rate=0.05, class_weight="balanced",
                min_samples_leaf=20, l2_regularization=1.0, early_stopping=False,
                random_state=SEED, **parameters,
            )),
        ])
        model.fit(train[FEATURE_COLUMNS], train.label)
        scores = model.predict_proba(validation[FEATURE_COLUMNS])[:, 1]
        metrics = binary_metrics(validation.label, scores, 0.5)
        candidates.append({**parameters, **metrics})
        print(f"{parameters}: validation AP={metrics['average_precision']:.4f}", flush=True)
        if metrics["average_precision"] > best_ap:
            best_model, best_parameters, best_ap = model, parameters.copy(), metrics["average_precision"]
    scores = best_model.predict_proba(validation[FEATURE_COLUMNS])[:, 1]
    threshold = select_threshold(validation.label, scores)
    return best_model, best_parameters, threshold, candidates


def evaluate_frame(frame, artifact):
    scores = artifact["pipeline"].predict_proba(frame[artifact["feature_columns"]])[:, 1]
    threshold = artifact["threshold"]
    predictions = frame[["participant_key", "label", "subset", "gender"]].copy()
    predictions["model"] = "gradient_boosting"
    predictions["score"] = scores
    predictions["threshold"] = threshold
    predictions["prediction"] = (scores >= threshold).astype(int)
    groups = []
    for field in ("subset", "gender"):
        for group, rows in predictions.groupby(field, dropna=False):
            groups.append({"group_by": field, "group": str(group),
                           **binary_metrics(rows.label, rows.score, threshold)})
    return {"metrics": binary_metrics(frame.label, scores, threshold), "subgroups": groups}, predictions


def run(project=PROJECT):
    processed = project / "data/processed"
    original = json.loads((project / "models/gradient_boosting/metadata.json").read_text())
    hashes = {name: hashlib.sha256((processed / name).read_bytes()).hexdigest()
              for name in original["input_sha256"]}
    if hashes != original["input_sha256"]:
        raise ValueError("Inputs differ from the saved training run.")
    train, validation, test_count = load_data(processed)
    print(f"Train={len(train)}, validation={len(validation)}, test={test_count}", flush=True)
    model, parameters, threshold, candidates = fit_gradient_boosting(train, validation)
    artifact = {"pipeline": model, "feature_columns": FEATURE_COLUMNS,
                "positive_label": 1, "threshold": threshold, "selected_parameters": parameters}
    model_dir = project / "models/gradient_boosting"
    output = project / "results/gradient_boosting"
    model_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "gradient_boosting.joblib"
    joblib.dump(artifact, model_path)
    restored = joblib.load(model_path)
    np.testing.assert_allclose(
        model.predict_proba(validation[FEATURE_COLUMNS]),
        restored["pipeline"].predict_proba(validation[FEATURE_COLUMNS]),
    )
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
        "training_participants": len(train), "validation_participants": len(validation),
        "test_participants": test_count, "input_sha256": hashes, "model_sha256": model_hash,
        "feature_columns": FEATURE_COLUMNS, "candidates": CANDIDATES,
        "selected_parameters": parameters, "selected_threshold": threshold,
        "classifier_parameters": model.named_steps["classifier"].get_params(),
        "model_selection": "Highest validation average precision; ties prefer first candidate",
        "threshold_selection": "Highest validation balanced accuracy; ties prefer closest to 0.5, then higher",
        "preprocessing_fit_split": "train",
        "comparison_note": "Exploratory model selection reused an already-inspected test set; this is not a fresh independent test estimate.",
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__, "joblib": joblib.__version__,
                     "scipy": version("scipy"), "threadpoolctl": version("threadpoolctl")},
        "python_version": platform.python_version(),
    }
    # Save selection decisions before evaluating any test predictions.
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    pd.DataFrame(candidates).to_csv(output / "candidate_metrics.csv", index=False)

    frame = pd.read_csv(processed / "manifest.csv").merge(
        pd.read_csv(processed / "splits.csv"), on="participant_key", validate="one_to_one"
    ).merge(pd.read_csv(processed / "features.csv"), on="participant_key", validate="one_to_one")
    test = frame.loc[frame.split == "test"].sort_values("participant_key").copy()
    if len(test) != test_count or test_count != original["test_participants"]:
        raise ValueError("Unexpected test count.")
    if set(test.participant_key) & (set(train.participant_key) | set(validation.participant_key)):
        raise ValueError("Overlapping participant assignments.")
    if set(test.label) != {0, 1} or np.isinf(test[FEATURE_COLUMNS].to_numpy(dtype=float)).any():
        raise ValueError("Test labels or feature values are invalid.")
    reports = {}
    for split, rows in (("validation", validation), ("test", test)):
        report, predictions = evaluate_frame(rows, restored)
        report.update({"evaluation_split": split, "selection_note": metadata["comparison_note"],
                       "confusion_matrix_order": "rows=true [0,1], columns=predicted [0,1]"})
        predictions["split"] = split
        (output / f"{split}_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        predictions.to_csv(output / f"{split}_predictions.csv", index=False)
        reports[split] = report
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != model_hash:
        raise RuntimeError("Saved model changed during evaluation.")
    print(f"Selected parameters: {parameters}; threshold={threshold:.6f}")
    print(json.dumps(reports["test"]["metrics"], indent=2))
    print(f"Saved model: {model_path}\nSaved results: {output}")
    return reports


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
