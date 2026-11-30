import tempfile
import unittest
from pathlib import Path
import pandas as pd
from src.dataset import FEATURE_COLUMNS, load_data


class SplitTests(unittest.TestCase):
    def test_key_alignment_and_test_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            keys = list("abcdef")
            pd.DataFrame({"participant_key": keys, "label": [0, 1, 0, 1, 0, 1],
                          "subset": ["HDS"] * 6, "gender": ["f"] * 6}).to_csv(root / "manifest.csv", index=False)
            splits = pd.DataFrame({"participant_key": keys, "split": ["train"] * 2 + ["validation"] * 2 + ["test"] * 2})
            splits.to_csv(root / "splits.csv", index=False)
            features = pd.DataFrame({"participant_key": keys, **{name: range(6) for name in FEATURE_COLUMNS}})
            features.iloc[::-1].to_csv(root / "features.csv", index=False)
            train, validation, test_count = load_data(root)
            self.assertEqual(train.participant_key.tolist(), ["a", "b"])
            self.assertEqual(validation.participant_key.tolist(), ["c", "d"])
            self.assertEqual(validation[FEATURE_COLUMNS[0]].tolist(), [2, 3])
            self.assertEqual(test_count, 2)
            # Alter held-out test features: training and validation inputs must be identical.
            features.loc[features.participant_key.isin(["e", "f"]), FEATURE_COLUMNS] = 999999
            features.to_csv(root / "features.csv", index=False)
            new_train, new_validation, _ = load_data(root)
            pd.testing.assert_frame_equal(train, new_train)
            pd.testing.assert_frame_equal(validation, new_validation)
            pd.concat([splits, splits.iloc[[0]]]).to_csv(root / "splits.csv", index=False)
            with self.assertRaises(ValueError):
                load_data(root)
