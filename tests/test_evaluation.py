import unittest
import numpy as np
from src.evaluate import binary_metrics, select_threshold


class MetricsTests(unittest.TestCase):
    def test_hand_calculated_confusion_matrix(self):
        result = binary_metrics([0, 0, 1, 1], [0.1, 0.8, 0.4, 0.9])
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        for metric in ["accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy"]:
            self.assertEqual(result[metric], 0.5)
        self.assertAlmostEqual(result["roc_auc"], 0.75)
        self.assertAlmostEqual(result["average_precision"], 5 / 6)

    def test_no_positive_predictions(self):
        result = binary_metrics([0, 0, 1], [0, 0, 0])
        self.assertEqual(result["precision"], 0)
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(result["average_precision"], 1 / 3)

    def test_single_class_auc_is_undefined(self):
        result = binary_metrics([0, 0], [0.1, 0.8])
        for metric in ["roc_auc", "recall", "balanced_accuracy", "average_precision"]:
            self.assertIsNone(result[metric])

    def test_threshold_finds_perfect_boundary(self):
        threshold = select_threshold([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(threshold, 0.3)
        self.assertEqual(binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4], threshold)["balanced_accuracy"], 1)

    def test_threshold_tie_prefers_default(self):
        self.assertEqual(select_threshold([0, 1], [0, 0]), 0.5)

    def test_bad_scores_are_rejected(self):
        for scores in [[np.nan, 0], [0.2, 1.1], [0.2]]:
            with self.assertRaises(ValueError):
                binary_metrics([0, 1], scores)
