"""The committed inference bundle must work without any training data."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.dataset import AU_COLUMNS, FEATURE_COLUMNS, summarize_visual


PROJECT = Path(__file__).resolve().parents[1]


class PackagedModelTests(unittest.TestCase):
    def test_csv_to_saved_model_without_dataset(self):
        directory = PROJECT / "models/gradient_boosting"
        metadata = json.loads((directory / "metadata.json").read_text())
        path = directory / "gradient_boosting.joblib"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), metadata["model_sha256"])
        artifact = joblib.load(path)
        self.assertEqual(artifact["feature_columns"], FEATURE_COLUMNS)
        self.assertEqual(artifact["threshold"], metadata["selected_threshold"])
        self.assertEqual(artifact["positive_label"], 1)
        self.assertEqual(list(artifact["pipeline"].classes_), [0, 1])
        self.assertEqual(type(artifact["pipeline"].named_steps["classifier"]).__name__,
                         "HistGradientBoostingClassifier")
        # Entirely synthetic AU measurements, not participant data.
        with tempfile.TemporaryDirectory() as temporary:
            csv = Path(temporary) / "synthetic.csv"
            frame = pd.DataFrame({name: [0., 1., 2., 1.] for name in AU_COLUMNS})
            frame.assign(success=1).to_csv(csv, index=False)
            features, quality = summarize_visual(csv)
        self.assertEqual(quality["successful_frames"], 4)
        self.assertEqual(quality["status"], "ok")
        with threadpool_limits(limits=2):
            scores = artifact["pipeline"].predict_proba(pd.DataFrame([features])[FEATURE_COLUMNS])
        self.assertEqual(scores.shape, (1, 2))
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())
        np.testing.assert_allclose(scores.sum(axis=1), 1)
        self.assertIn(int(scores[0, 1] >= artifact["threshold"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
