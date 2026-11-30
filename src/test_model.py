"""Evaluate the saved boosted model without training or selecting a threshold.

Run: python src/test_model.py (requires the local processed dataset).
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if __package__:
    from .dataset import FEATURE_COLUMNS, load_data
    from .train import evaluate_frame
else:
    from dataset import FEATURE_COLUMNS, load_data
    from train import evaluate_frame


PROJECT = Path(__file__).resolve().parents[1]


def evaluate_saved_test(project=PROJECT):
    processed = project / "data/processed"
    model_dir = project / "models/gradient_boosting"
    metadata = json.loads((model_dir / "metadata.json").read_text())
    for name, expected in metadata["input_sha256"].items():
        if hashlib.sha256((processed / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Processed inputs differ from the saved training run.")
    path = model_dir / "gradient_boosting.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("Saved model differs from its metadata.")
    artifact = joblib.load(path)
    if artifact["feature_columns"] != FEATURE_COLUMNS or artifact["positive_label"] != 1:
        raise ValueError("Unexpected saved model schema.")
    if artifact["threshold"] != metadata["selected_threshold"]:
        raise ValueError("Saved threshold differs from its metadata.")
    if list(artifact["pipeline"].classes_) != [0, 1]:
        raise ValueError("Unexpected classifier class order.")
    train, validation, expected_count = load_data(processed)
    frame = pd.read_csv(processed / "manifest.csv").merge(
        pd.read_csv(processed / "splits.csv"), on="participant_key", validate="one_to_one"
    ).merge(pd.read_csv(processed / "features.csv"), on="participant_key", validate="one_to_one")
    test = frame.loc[frame.split == "test"].sort_values("participant_key").copy()
    if len(test) != expected_count or len(test) != metadata["test_participants"]:
        raise ValueError("Unexpected test participant count.")
    if set(test.participant_key) & (set(train.participant_key) | set(validation.participant_key)):
        raise ValueError("Test participants overlap training or validation.")
    if set(test.label) != {0, 1} or np.isinf(test[FEATURE_COLUMNS].to_numpy(dtype=float)).any():
        raise ValueError("Invalid test labels or features.")
    with threadpool_limits(limits=2):
        report, predictions = evaluate_frame(test, artifact)
    report.update({"evaluation_split": "test", "selection_note": metadata["comparison_note"],
                   "confusion_matrix_order": "rows=true [0,1], columns=predicted [0,1]"})
    predictions["split"] = "test"
    output = project / "results/gradient_boosting"
    output.mkdir(parents=True, exist_ok=True)
    (output / "test_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    predictions.to_csv(output / "test_predictions.csv", index=False)
    print(json.dumps(report["metrics"], indent=2))
    return report


if __name__ == "__main__":
    evaluate_saved_test()
