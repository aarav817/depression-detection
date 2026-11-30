"""Synthetic checks for training-only preprocessing and frozen inference."""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from unittest.mock import Mock
from threadpoolctl import threadpool_limits

from src.dataset import FEATURE_COLUMNS
from src.evaluate import select_threshold
from src.train import CANDIDATES, evaluate_frame, fit_gradient_boosting


class GradientBoostingTests(unittest.TestCase):
    def test_training_only_imputation_and_validation_selection(self):
        train = pd.DataFrame({name: np.arange(60, dtype=float) for name in FEATURE_COLUMNS})
        train["label"] = [0, 1] * 30
        validation = pd.DataFrame({name: [1000., 2000., 3000., 4000.] for name in FEATURE_COLUMNS})
        validation["label"] = [0, 1, 0, 1]
        with threadpool_limits(limits=2), contextlib.redirect_stdout(io.StringIO()):
            model, parameters, threshold, candidates = fit_gradient_boosting(train, validation, max_iter=5)
            scores = model.predict_proba(validation[FEATURE_COLUMNS])[:, 1]
        np.testing.assert_allclose(model.named_steps["imputer"].statistics_, 29.5)
        winner = max(range(len(candidates)), key=lambda index: candidates[index]["average_precision"])
        self.assertEqual(parameters, CANDIDATES[winner])
        self.assertEqual(threshold, select_threshold(validation.label, scores))

    def test_inference_honors_frozen_threshold_without_fitting(self):
        frame = pd.DataFrame({name: [0., 1.] for name in FEATURE_COLUMNS})
        frame = frame.assign(participant_key=["a", "b"], label=[0, 1], subset="HDS", gender="f")
        model = Mock()
        model.predict_proba.return_value = np.array([[0.25, 0.75], [0.25, 0.75]])
        artifact = {"pipeline": model, "feature_columns": FEATURE_COLUMNS, "threshold": 0.8}
        with patch.object(model, "fit", side_effect=AssertionError("Must not fit")):
            report, predictions = evaluate_frame(frame, artifact)
        self.assertEqual(report["metrics"]["confusion_matrix"], [[1, 0], [1, 0]])
        self.assertTrue((predictions.score == 0.75).all())
        self.assertTrue((predictions.prediction == 0).all())


if __name__ == "__main__":
    unittest.main()
