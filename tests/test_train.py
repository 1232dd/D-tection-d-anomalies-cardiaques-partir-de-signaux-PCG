import tempfile
import unittest
from pathlib import Path

import numpy as np

from pcg_project.features import MFCC_COUNT, SIGNAL_FEATURE_COUNT
from pcg_project.train import (
    _assemble_feature_sets,
    _select_macc_threshold,
    _source_class_sample_weights,
    run_evaluation,
    run_nested_evaluation,
)


class FeatureSetAssemblyTests(unittest.TestCase):
    def test_assembles_temporal_and_spectral_ablations(self):
        mfcc = np.arange(2 * 2 * MFCC_COUNT, dtype=np.float32).reshape(
            2, 2 * MFCC_COUNT
        )
        signal = np.arange(
            2 * SIGNAL_FEATURE_COUNT, dtype=np.float32
        ).reshape(2, SIGNAL_FEATURE_COUNT)

        feature_sets = _assemble_feature_sets(mfcc, signal)

        mean_features = signal[:, :8]
        std_features = signal[:, 8:]
        temporal = np.concatenate(
            (mean_features[:, :2], std_features[:, :2]), axis=1
        )
        spectral = np.concatenate(
            (mean_features[:, 2:], std_features[:, 2:]), axis=1
        )
        np.testing.assert_array_equal(
            feature_sets["mfcc_plus_temporal"][:, 2 * MFCC_COUNT :],
            temporal,
        )
        np.testing.assert_array_equal(
            feature_sets["mfcc_plus_spectral"][:, 2 * MFCC_COUNT :],
            spectral,
        )
        np.testing.assert_array_equal(
            feature_sets["mfcc_plus_signal"][:, 2 * MFCC_COUNT :],
            signal,
        )
        self.assertEqual(feature_sets["mfcc_plus_temporal"].shape[1], 30)
        self.assertEqual(feature_sets["mfcc_plus_spectral"].shape[1], 38)
        self.assertEqual(feature_sets["mfcc_plus_signal"].shape[1], 42)


class NestedEvaluationTests(unittest.TestCase):
    def test_source_class_weights_give_each_group_equal_total_weight(self):
        labels = np.array([0] * 6 + [1] * 2 + [0] * 2 + [1] * 6)
        sources = np.array(["a"] * 8 + ["b"] * 8)

        weights = _source_class_sample_weights(labels, sources)

        self.assertAlmostEqual(float(weights.mean()), 1.0)
        for source in ("a", "b"):
            for label in (0, 1):
                group_weights = weights[(sources == source) & (labels == label)]
                self.assertAlmostEqual(float(group_weights.sum()), 4.0)

    def test_source_class_weighting_works_with_linear_svm(self):
        rng = np.random.default_rng(0)
        sources = np.repeat(["a", "b", "c"], 20)
        labels = np.tile([0, 1], 30)
        features = rng.normal(size=(60, 3)) + labels[:, None]

        with tempfile.TemporaryDirectory() as temp_dir:
            result = run_nested_evaluation(
                {"mfcc": features},
                labels,
                sources,
                Path(temp_dir),
                source_weighting="source-class",
                model_type="linear-svm",
            )

        self.assertEqual(result["model_type"], "linear-svm")
        self.assertEqual(
            result["selection"]["training_weighting"], "source-class"
        )

    def test_source_class_weights_reject_missing_source_class(self):
        labels = np.array([0, 1, 0])
        sources = np.array(["a", "a", "b"])

        with self.assertRaisesRegex(ValueError, "does not contain both classes"):
            _source_class_sample_weights(labels, sources)

    def test_svm_c_values_must_be_positive_finite_and_unique(self):
        labels = np.tile([0, 1], 3)
        sources = np.repeat(["a", "b", "c"], 2)
        feature_sets = {"mfcc": np.zeros((len(labels), 1))}
        invalid_candidates = (
            ((0.0, 1.0), "finite positive"),
            ((float("nan"),), "finite positive"),
            ((1.0, 1.0), "duplicates"),
        )

        for candidates, message in invalid_candidates:
            with self.subTest(candidates=candidates):
                with tempfile.TemporaryDirectory() as temp_dir:
                    with self.assertRaisesRegex(ValueError, message):
                        run_nested_evaluation(
                            feature_sets,
                            labels,
                            sources,
                            Path(temp_dir),
                            model_type="linear-svm",
                            svm_c_values=candidates,
                        )

    def test_threshold_maximizes_macc_then_specificity(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([-2.0, 1.0, 0.0, 2.0])

        threshold, metrics = _select_macc_threshold(labels, scores)

        self.assertEqual(threshold, 2.0)
        self.assertEqual(metrics.macc, 0.75)
        self.assertEqual(metrics.specificity, 1.0)

    def test_outer_test_labels_do_not_affect_inner_feature_selection(self):
        random = np.random.RandomState(7)
        labels = np.tile(np.repeat([0, 1], 4), 3)
        sources = np.repeat(["source-a", "source-b", "source-c"], 8)
        signal = labels[:, np.newaxis] + random.normal(
            scale=0.2, size=(len(labels), 2)
        )
        feature_sets = {
            "mfcc": signal,
            "mfcc_plus_signal": np.column_stack(
                (signal, random.normal(size=(len(labels), 2)))
            ),
        }
        changed_labels = labels.copy()
        outer_test_mask = sources == "source-a"
        changed_labels[outer_test_mask] = 1 - changed_labels[outer_test_mask]

        with tempfile.TemporaryDirectory() as temp_dir:
            baseline = run_nested_evaluation(
                feature_sets,
                labels,
                sources,
                Path(temp_dir) / "baseline",
                tune_threshold=True,
            )
            default = run_nested_evaluation(
                feature_sets,
                labels,
                sources,
                Path(temp_dir) / "default",
            )
            source_weighted = run_nested_evaluation(
                feature_sets,
                labels,
                sources,
                Path(temp_dir) / "source-weighted",
                source_weighting="source-class",
            )
            linear_svm = run_nested_evaluation(
                feature_sets,
                labels,
                sources,
                Path(temp_dir) / "linear-svm",
                model_type="linear-svm",
                svm_c_values=(0.1, 1.0, 10.0),
            )
            changed_linear_svm = run_nested_evaluation(
                feature_sets,
                changed_labels,
                sources,
                Path(temp_dir) / "changed-linear-svm",
                model_type="linear-svm",
                svm_c_values=(0.1, 1.0, 10.0),
            )
            changed = run_nested_evaluation(
                feature_sets,
                changed_labels,
                sources,
                Path(temp_dir) / "changed",
                tune_threshold=True,
            )

        self.assertEqual(
            baseline["selection"]["outer_folds"][0],
            changed["selection"]["outer_folds"][0],
        )
        self.assertTrue(
            baseline["selection"]["threshold_tuning_enabled"]
        )
        self.assertFalse(
            default["selection"]["threshold_tuning_enabled"]
        )
        self.assertEqual(
            source_weighted["selection"]["training_weighting"],
            "source-class",
        )
        self.assertEqual(linear_svm["model_type"], "linear-svm")
        self.assertEqual(len(linear_svm["selection"]["outer_folds"]), 3)
        self.assertEqual(
            linear_svm["selection"]["svm_c_candidates"],
            [0.1, 1.0, 10.0],
        )
        self.assertEqual(
            linear_svm["selection"]["outer_folds"][0],
            changed_linear_svm["selection"]["outer_folds"][0],
        )
        self.assertIn(
            linear_svm["selection"]["outer_folds"][0]["selected_c"],
            (0.1, 1.0, 10.0),
        )
        for fold in linear_svm["selection"]["outer_folds"]:
            best_c, best_feature = max(
                (
                    (float(c_value), feature_name)
                    for c_value, feature_scores in fold[
                        "inner_macc_by_c"
                    ].items()
                    for feature_name, score in feature_scores.items()
                ),
                key=lambda candidate: fold["inner_macc_by_c"][
                    str(candidate[0])
                ][candidate[1]],
            )
            self.assertEqual(fold["selected_c"], best_c)
            self.assertEqual(fold["selected_feature_set"], best_feature)
        self.assertIn("macc", linear_svm["evaluation"]["int8"])
        self.assertNotIn(
            "float_threshold",
            default["selection"]["outer_folds"][0],
        )
        self.assertEqual(
            baseline["evaluation"]["protocol"],
            "nested leave-one-source-out",
        )
        self.assertEqual(len(baseline["selection"]["outer_folds"]), 3)
        confusion = baseline["evaluation"]["float"]["confusion_matrix"]
        prediction_count = sum(
            sum(class_counts.values()) for class_counts in confusion.values()
        )
        self.assertEqual(prediction_count, len(labels))


class EvaluationTests(unittest.TestCase):
    def test_linear_svm_saves_deployment_proxy_and_model_files(self):
        labels = np.tile([0, 1], 3)
        sources = np.repeat(["source-a", "source-b", "source-c"], 2)
        features = np.array(
            [
                [-2.0, -1.0],
                [-1.0, 0.0],
                [-0.5, 0.5],
                [0.5, 1.0],
                [1.0, -0.5],
                [2.0, 1.5],
            ],
            dtype=np.float32,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "svm"
            result = run_evaluation(
                features,
                labels,
                sources,
                output_dir,
                feature_set="mfcc_plus_signal",
                model_type="linear-svm",
                model_c=0.25,
            )
            self.assertTrue((output_dir / "model_float.npz").is_file())
            self.assertTrue((output_dir / "model_int8.npz").is_file())

        self.assertEqual(result["model_type"], "linear-svm")
        self.assertEqual(result["model_parameters"], {"C": 0.25})
        self.assertGreater(
            result["deployment_proxy"]["float_latency_seconds_per_recording"],
            0,
        )
        self.assertGreater(
            result["deployment_proxy"]["int8_latency_seconds_per_recording"],
            0,
        )
        self.assertGreater(
            result["deployment_proxy"]["float_single_record_latency_seconds"],
            0,
        )
        self.assertGreater(
            result["deployment_proxy"]["int8_single_record_latency_seconds"],
            0,
        )


if __name__ == "__main__":
    unittest.main()
