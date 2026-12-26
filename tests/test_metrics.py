import unittest

from pcg_project.metrics import binary_metrics


class BinaryMetricsTests(unittest.TestCase):
    def test_calculates_sensitivity_specificity_and_macc(self):
        metrics = binary_metrics(
            y_true=[0, 0, 1, 1],
            y_pred=[0, 1, 1, 1],
        )

        self.assertEqual(metrics.true_positive, 2)
        self.assertEqual(metrics.true_negative, 1)
        self.assertEqual(metrics.false_positive, 1)
        self.assertEqual(metrics.false_negative, 0)
        self.assertEqual(metrics.sensitivity, 1.0)
        self.assertEqual(metrics.specificity, 0.5)
        self.assertEqual(metrics.macc, 0.75)
        self.assertEqual(
            metrics.confusion_matrix(),
            {
                "true_normal": {
                    "predicted_normal": 1,
                    "predicted_abnormal": 1,
                },
                "true_abnormal": {
                    "predicted_normal": 0,
                    "predicted_abnormal": 2,
                },
            },
        )

    def test_rejects_mismatched_label_lengths(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            binary_metrics([0, 1], [1])

    def test_rejects_non_binary_labels_including_unsure(self):
        with self.assertRaisesRegex(ValueError, "binary"):
            binary_metrics([0, 1, 2], [0, 1, 1])

    def test_rejects_test_set_without_both_classes(self):
        with self.assertRaisesRegex(ValueError, "both classes"):
            binary_metrics([1, 1], [1, 0])


if __name__ == "__main__":
    unittest.main()
