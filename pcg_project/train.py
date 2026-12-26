"""Run source-wise PCG baseline and INT8 evaluation."""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from sklearn.metrics import f1_score, roc_curve

from pcg_project.dataset import load_recordings
from pcg_project.features import (
    FEATURE_VERSION,
    MFCC_COUNT,
    SIGNAL_FEATURE_COUNT,
    SIGNAL_TEMPORAL_FEATURE_COUNT,
    extract_recording_feature_sets,
    extract_signal_summary,
    read_pcm_recording,
)
from pcg_project.metrics import binary_metrics
from pcg_project.model import (
    make_float_model,
    make_linear_svm_model,
    quantize_model,
    save_float_model,
    save_quantized_model,
)


def _assemble_feature_sets(
    mfcc_features: np.ndarray, signal_features: np.ndarray
) -> dict[str, np.ndarray]:
    """Combine MFCCs with temporal and spectral signal-feature groups."""
    mean_features = signal_features[:, : SIGNAL_FEATURE_COUNT // 2]
    std_features = signal_features[:, SIGNAL_FEATURE_COUNT // 2 :]
    temporal_features = np.concatenate(
        (
            mean_features[:, : SIGNAL_TEMPORAL_FEATURE_COUNT // 2],
            std_features[:, : SIGNAL_TEMPORAL_FEATURE_COUNT // 2],
        ),
        axis=1,
    )
    spectral_features = np.concatenate(
        (
            mean_features[:, SIGNAL_TEMPORAL_FEATURE_COUNT // 2 :],
            std_features[:, SIGNAL_TEMPORAL_FEATURE_COUNT // 2 :],
        ),
        axis=1,
    )
    return {
        "mfcc": mfcc_features,
        "mfcc_plus_temporal": np.concatenate(
            (mfcc_features, temporal_features), axis=1
        ).astype(np.float32, copy=False),
        "mfcc_plus_spectral": np.concatenate(
            (mfcc_features, spectral_features), axis=1
        ).astype(np.float32, copy=False),
        "mfcc_plus_signal": np.concatenate(
            (mfcc_features, signal_features), axis=1
        ).astype(np.float32, copy=False),
    }


def load_or_extract_features(data_root: Path, cache_path: Path):
    """Load or extract MFCC and engineered PCG feature sets."""
    recordings = load_recordings(data_root)
    record_ids = np.asarray([record.record_id for record in recordings])
    sources = np.asarray([record.source for record in recordings])
    labels = np.asarray([record.label for record in recordings], dtype=np.int64)

    cached_mfcc = None
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            cache_metadata_matches = (
                np.array_equal(cache["record_ids"], record_ids)
                and np.array_equal(cache["sources"], sources)
                and np.array_equal(cache["labels"], labels)
            )
            if cache_metadata_matches:
                if (
                    int(cache["feature_version"]) == FEATURE_VERSION
                    and "mfcc_features" in cache.files
                    and "signal_features" in cache.files
                ):
                    return (
                        _assemble_feature_sets(
                            cache["mfcc_features"].astype(
                                np.float32, copy=False
                            ),
                            cache["signal_features"].astype(
                                np.float32, copy=False
                            ),
                        ),
                        labels,
                        sources,
                    )
                if int(cache["feature_version"]) == 1 and "features" in cache.files:
                    cached_mfcc = cache["features"].astype(
                        np.float32, copy=True
                    )

    mfcc_features = np.empty((len(recordings), 2 * MFCC_COUNT), dtype=np.float32)
    signal_features = np.empty(
        (len(recordings), SIGNAL_FEATURE_COUNT), dtype=np.float32
    )
    for index, recording in enumerate(recordings, start=1):
        if cached_mfcc is None:
            mfcc_features[index - 1], signal_features[index - 1] = (
                extract_recording_feature_sets(recording.path)
            )
        else:
            mfcc_features[index - 1] = cached_mfcc[index - 1]
            signal_features[index - 1] = extract_signal_summary(
                read_pcm_recording(recording.path)
            )
        if index % 250 == 0 or index == len(recordings):
            print(f"Extracted features for {index}/{len(recordings)} recordings")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        feature_version=np.asarray(FEATURE_VERSION, dtype=np.int64),
        record_ids=record_ids,
        sources=sources,
        labels=labels,
        mfcc_features=mfcc_features,
        signal_features=signal_features,
    )
    return _assemble_feature_sets(mfcc_features, signal_features), labels, sources


def _measure_latency(predict, features: np.ndarray, repeats: int = 20) -> float:
    """Return mean per-record prediction latency after a warm-up call."""
    predict(features[: min(16, len(features))])
    started = time.perf_counter()
    predicted_count = 0
    for _ in range(repeats):
        predict(features)
        predicted_count += len(features)
    return (time.perf_counter() - started) / predicted_count


def _measure_single_record_latency(
    predict, features: np.ndarray, repeats: int = 1000
) -> float:
    """Return mean latency for repeated one-record predictions."""
    sample = features[:1]
    predict(sample)
    started = time.perf_counter()
    for _ in range(repeats):
        predict(sample)
    return (time.perf_counter() - started) / repeats


def _source_metrics(labels, predictions, sources):
    report = {}
    for source in sorted(np.unique(sources).tolist()):
        mask = sources == source
        metrics = binary_metrics(labels[mask], predictions[mask])
        report[source] = {
            "records": int(mask.sum()),
            "sensitivity": metrics.sensitivity,
            "specificity": metrics.specificity,
            "macc": metrics.macc,
            "confusion_matrix": metrics.confusion_matrix(),
        }
    return report


def _prediction_report(labels, predictions, sources):
    metrics = binary_metrics(labels, predictions)
    return {
        "sensitivity": metrics.sensitivity,
        "specificity": metrics.specificity,
        "macc": metrics.macc,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": metrics.confusion_matrix(),
        "per_source": _source_metrics(labels, predictions, sources),
    }


def _select_macc_threshold(labels: np.ndarray, scores: np.ndarray):
    """Choose an inner-validation threshold maximizing MAcc, then specificity."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.size != scores.size or labels.size == 0:
        raise ValueError("Threshold selection requires matching non-empty arrays")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Decision scores must be finite")

    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        labels, scores, drop_intermediate=False
    )
    thresholds = np.asarray(thresholds, dtype=np.float64).copy()
    thresholds[np.isposinf(thresholds)] = np.nextafter(
        np.max(scores), np.inf
    )
    specificity = 1.0 - false_positive_rate
    macc = (true_positive_rate + specificity) / 2.0
    best_index = max(
        range(len(thresholds)),
        key=lambda index: (
            macc[index],
            specificity[index],
            -abs(thresholds[index]),
        ),
    )
    threshold = float(thresholds[best_index])
    metrics = binary_metrics(labels, (scores >= threshold).astype(np.int64))
    return threshold, metrics


def _source_class_sample_weights(
    labels: np.ndarray, sources: np.ndarray
) -> np.ndarray:
    """Give each source/class group equal total weight, with mean weight one."""
    labels = np.asarray(labels)
    sources = np.asarray(sources)
    if labels.ndim != 1 or sources.ndim != 1 or labels.size != sources.size:
        raise ValueError("Labels and sources must be matching one-dimensional arrays")
    if labels.size == 0 or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Source-class balancing requires both labels 0 and 1")

    unique_sources = np.unique(sources)
    weights = np.empty(labels.size, dtype=np.float64)
    group_weight = labels.size / (len(unique_sources) * 2)
    for source in unique_sources:
        for label in (0, 1):
            mask = (sources == source) & (labels == label)
            group_size = int(np.count_nonzero(mask))
            if group_size == 0:
                raise ValueError(
                    f"Source {source} does not contain both classes"
                )
            weights[mask] = group_weight / group_size
    return weights


def _fit_nested_model(
    features: np.ndarray,
    labels: np.ndarray,
    sources: np.ndarray,
    seed: int,
    source_weighting: str,
    model_type: str,
    model_c: Optional[float] = None,
):
    """Fit one nested-fold model using the requested training weights."""
    if source_weighting == "record":
        model = _make_nested_model(
            seed, model_type, "balanced", model_c
        )
        model.fit(features, labels)
        return model
    if source_weighting != "source-class":
        raise ValueError(
            "source_weighting must be 'record' or 'source-class'"
        )

    sample_weights = _source_class_sample_weights(labels, sources)
    model = _make_nested_model(seed, model_type, None, model_c)
    classifier_step = model.steps[-1][0]
    model.fit(
        features,
        labels,
        standardscaler__sample_weight=sample_weights,
        **{f"{classifier_step}__sample_weight": sample_weights},
    )
    return model


def _make_nested_model(
    seed: int,
    model_type: str,
    class_weight: Optional[str],
    model_c: Optional[float] = None,
):
    if model_type == "logistic":
        return make_float_model(seed, class_weight=class_weight)
    if model_type == "linear-svm":
        return make_linear_svm_model(
            seed, class_weight=class_weight, c=1.0 if model_c is None else model_c
        )
    raise ValueError("model_type must be 'logistic' or 'linear-svm'")


def run_evaluation(
    features: np.ndarray,
    labels: np.ndarray,
    sources: np.ndarray,
    output_dir: Path,
    seed: int = 42,
    feature_set: str = "mfcc",
    model_type: str = "logistic",
    model_c: float = 1.0,
):
    """Evaluate held-out sources, then measure and save a full-data model."""
    if len(np.unique(sources)) < 2:
        raise ValueError("At least two source datasets are needed for evaluation")
    if not np.array_equal(np.unique(labels), np.array([0, 1])):
        raise ValueError("Evaluation requires both normal and abnormal labels")
    if model_type not in ("logistic", "linear-svm"):
        raise ValueError("model_type must be 'logistic' or 'linear-svm'")
    if model_type == "linear-svm" and (
        not math.isfinite(model_c) or model_c <= 0
    ):
        raise ValueError("SVM C must be a finite positive number")

    float_predictions = np.empty_like(labels)
    quantized_predictions = np.empty_like(labels)
    for source in sorted(np.unique(sources).tolist()):
        test_mask = sources == source
        train_mask = ~test_mask
        if not np.array_equal(np.unique(labels[train_mask]), np.array([0, 1])):
            raise ValueError(
                f"Training data without source {source} does not contain both classes"
            )

        float_model = _make_nested_model(
            seed,
            model_type,
            "balanced",
            model_c if model_type == "linear-svm" else None,
        )
        float_model.fit(features[train_mask], labels[train_mask])
        quantized_model = quantize_model(float_model)
        float_predictions[test_mask] = float_model.predict(features[test_mask])
        quantized_predictions[test_mask] = quantized_model.predict(
            features[test_mask]
        )

    float_report = _prediction_report(labels, float_predictions, sources)
    quantized_report = _prediction_report(
        labels, quantized_predictions, sources
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    final_float_model = _make_nested_model(
        seed,
        model_type,
        "balanced",
        model_c if model_type == "linear-svm" else None,
    )
    final_float_model.fit(features, labels)
    final_quantized_model = quantize_model(final_float_model)
    float_path = output_dir / "model_float.npz"
    quantized_path = output_dir / "model_int8.npz"
    save_float_model(final_float_model, float_path)
    save_quantized_model(final_quantized_model, quantized_path)

    full_features = features.astype(np.float32, copy=False)
    float_latency = _measure_latency(final_float_model.predict, full_features)
    quantized_latency = _measure_latency(
        final_quantized_model.predict, full_features
    )
    float_single_record_latency = _measure_single_record_latency(
        final_float_model.predict, full_features
    )
    quantized_single_record_latency = _measure_single_record_latency(
        final_quantized_model.predict, full_features
    )
    feature_count = int(features.shape[1])
    float_state_bytes = (3 * feature_count + 1) * np.dtype(np.float32).itemsize
    int8_state_bytes = (
        2 * feature_count * np.dtype(np.float32).itemsize
        + feature_count * np.dtype(np.int8).itemsize
        + 2 * np.dtype(np.float32).itemsize
    )
    result = {
        "model_type": model_type,
        "model_parameters": (
            {"C": model_c} if model_type == "linear-svm" else {}
        ),
        "dataset": {
            "recordings": int(len(labels)),
            "normal": int(np.count_nonzero(labels == 0)),
            "abnormal": int(np.count_nonzero(labels == 1)),
            "sources": sorted(np.unique(sources).tolist()),
        },
        "feature_set": {
            "name": feature_set,
            "feature_count": feature_count,
        },
        "evaluation": {
            "protocol": "leave-one-source-out",
            "folds": len(np.unique(sources)),
            "float": float_report,
            "int8": quantized_report,
        },
        "deployment_proxy": {
            "float_numeric_state_bytes": float_state_bytes,
            "int8_numeric_state_bytes": int8_state_bytes,
            "weight_precision": "float32 to int8",
            "weight_bytes_reduction_percent": 75.0,
            "float_model_file_bytes": float_path.stat().st_size,
            "int8_model_file_bytes": quantized_path.stat().st_size,
            "float_latency_seconds_per_recording": float_latency,
            "int8_latency_seconds_per_recording": quantized_latency,
            "float_single_record_latency_seconds": (
                float_single_record_latency
            ),
            "int8_single_record_latency_seconds": (
                quantized_single_record_latency
            ),
            "latency_scope": "precomputed features; batch average and single-record calls",
            "latency_measured_on": "current host CPU; not an embedded target",
        },
    }
    with (output_dir / "evaluation.json").open("w", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2)
    return result


def run_nested_evaluation(
    feature_sets: dict[str, np.ndarray],
    labels: np.ndarray,
    sources: np.ndarray,
    output_dir: Path,
    seed: int = 42,
    tune_threshold: bool = False,
    source_weighting: str = "record",
    model_type: str = "logistic",
    svm_c_values: Optional[Sequence[float]] = None,
):
    """Select features and evaluate one classifier inside nested source folds."""
    unique_sources = sorted(np.unique(sources).tolist())
    if len(unique_sources) < 3:
        raise ValueError(
            "Nested source-wise evaluation requires at least three sources"
        )
    if not np.array_equal(np.unique(labels), np.array([0, 1])):
        raise ValueError("Evaluation requires both normal and abnormal labels")
    if not feature_sets:
        raise ValueError("At least one feature set is required")
    if source_weighting not in ("record", "source-class"):
        raise ValueError(
            "source_weighting must be 'record' or 'source-class'"
        )
    if model_type not in ("logistic", "linear-svm"):
        raise ValueError("model_type must be 'logistic' or 'linear-svm'")
    if model_type == "logistic":
        if svm_c_values is not None:
            raise ValueError("svm_c_values can only be used with the linear SVM")
        model_c_values = (None,)
    else:
        model_c_values = (
            (1.0,)
            if svm_c_values is None
            else tuple(float(value) for value in svm_c_values)
        )
        if (
            not model_c_values
            or any(
                not math.isfinite(value) or value <= 0
                for value in model_c_values
            )
        ):
            raise ValueError("SVM C values must be finite positive numbers")
        if len(set(model_c_values)) != len(model_c_values):
            raise ValueError("SVM C values must not contain duplicates")
    if any(len(features) != len(labels) for features in feature_sets.values()):
        raise ValueError("Every feature set must have one row per label")

    float_predictions = np.empty_like(labels)
    quantized_predictions = np.empty_like(labels)
    outer_fold_results = []

    for outer_source in unique_sources:
        outer_test_mask = sources == outer_source
        outer_train_mask = ~outer_test_mask
        outer_train_labels = labels[outer_train_mask]
        outer_train_sources = sources[outer_train_mask]
        inner_sources = sorted(np.unique(outer_train_sources).tolist())
        inner_scores_by_c = {}
        inner_scores_for_threshold = {}

        for model_c in model_c_values:
            c_key = "default" if model_c is None else str(model_c)
            inner_scores_by_feature = {}
            for feature_name, features in feature_sets.items():
                outer_train_features = features[outer_train_mask]
                inner_predictions = np.empty_like(outer_train_labels)
                if tune_threshold:
                    inner_float_scores = np.empty(
                        len(outer_train_labels), dtype=np.float64
                    )
                    inner_int8_scores = np.empty(
                        len(outer_train_labels), dtype=np.float64
                    )
                for inner_source in inner_sources:
                    inner_test_mask = outer_train_sources == inner_source
                    inner_train_mask = ~inner_test_mask
                    if not np.array_equal(
                        np.unique(outer_train_labels[inner_train_mask]),
                        np.array([0, 1]),
                    ):
                        raise ValueError(
                            "Inner training data without source "
                            f"{inner_source} does not contain both classes"
                        )

                    inner_model = _fit_nested_model(
                        outer_train_features[inner_train_mask],
                        outer_train_labels[inner_train_mask],
                        outer_train_sources[inner_train_mask],
                        seed,
                        source_weighting,
                        model_type,
                        model_c,
                    )
                    inner_test_features = outer_train_features[inner_test_mask]
                    inner_predictions[inner_test_mask] = inner_model.predict(
                        inner_test_features
                    )
                    if tune_threshold:
                        inner_float_scores[inner_test_mask] = (
                            inner_model.decision_function(inner_test_features)
                        )
                        inner_int8_scores[inner_test_mask] = quantize_model(
                            inner_model
                        ).decision_function(inner_test_features)

                inner_scores_by_feature[feature_name] = binary_metrics(
                    outer_train_labels, inner_predictions
                ).macc
                if tune_threshold:
                    inner_scores_for_threshold[
                        (feature_name, model_c)
                    ] = (inner_float_scores, inner_int8_scores)
            inner_scores_by_c[c_key] = inner_scores_by_feature

        candidate_pairs = [
            (feature_name, model_c)
            for model_c in model_c_values
            for feature_name in feature_sets
        ]
        selected_feature_set, selected_model_c = max(
            candidate_pairs,
            key=lambda pair: inner_scores_by_c[
                "default" if pair[1] is None else str(pair[1])
            ][pair[0]],
        )
        inner_scores = {
            feature_name: max(
                inner_scores_by_c[
                    "default" if model_c is None else str(model_c)
                ][feature_name]
                for model_c in model_c_values
            )
            for feature_name in feature_sets
        }
        if tune_threshold:
            selected_inner_float_scores, selected_inner_int8_scores = (
                inner_scores_for_threshold[
                    (selected_feature_set, selected_model_c)
                ]
            )
            float_threshold, float_inner_metrics = _select_macc_threshold(
                outer_train_labels, selected_inner_float_scores
            )
            int8_threshold, int8_inner_metrics = _select_macc_threshold(
                outer_train_labels, selected_inner_int8_scores
            )
        else:
            float_threshold = 0.0
            int8_threshold = 0.0
        selected_features = feature_sets[selected_feature_set]
        outer_model = _fit_nested_model(
            selected_features[outer_train_mask],
            labels[outer_train_mask],
            sources[outer_train_mask],
            seed,
            source_weighting,
            model_type,
            selected_model_c,
        )
        quantized_model = quantize_model(outer_model)
        outer_test_features = selected_features[outer_test_mask]
        float_predictions[outer_test_mask] = (
            outer_model.decision_function(outer_test_features) >= float_threshold
        )
        quantized_predictions[outer_test_mask] = (
            quantized_model.decision_function(outer_test_features)
            >= int8_threshold
        )
        fold_result = {
            "held_out_source": outer_source,
            "inner_macc": inner_scores,
            "selected_feature_set": selected_feature_set,
        }
        if model_type == "linear-svm":
            fold_result["inner_macc_by_c"] = inner_scores_by_c
            fold_result["selected_c"] = selected_model_c
        if tune_threshold:
            fold_result.update(
                {
                    "float_threshold": float_threshold,
                    "float_threshold_inner_macc": float_inner_metrics.macc,
                    "float_threshold_inner_specificity": (
                        float_inner_metrics.specificity
                    ),
                    "int8_threshold": int8_threshold,
                    "int8_threshold_inner_macc": int8_inner_metrics.macc,
                    "int8_threshold_inner_specificity": (
                        int8_inner_metrics.specificity
                    ),
                }
            )
        outer_fold_results.append(fold_result)

    result = {
        "seed": seed,
        "model_type": model_type,
        "dataset": {
            "recordings": int(len(labels)),
            "normal": int(np.count_nonzero(labels == 0)),
            "abnormal": int(np.count_nonzero(labels == 1)),
            "sources": unique_sources,
        },
        "selection": {
            "metric": "macc",
            "inner_protocol": "leave-one-source-out within outer training sources",
            "training_weighting": source_weighting,
            "weighting_description": (
                "equal total sample weight per source/class group; weighted "
                "standardization and linear classifier"
                if source_weighting == "source-class"
                else "equal base weight per recording with balanced class weights"
            ),
            "threshold_rule": (
                (
                    "maximize inner MAcc; break ties by specificity, then "
                    "threshold closest to zero"
                    if tune_threshold
                    else "disabled; use the default zero-score threshold"
                )
            ),
            "threshold_tuning_enabled": tune_threshold,
            "candidate_feature_sets": list(feature_sets),
            "svm_c_candidates": (
                list(model_c_values)
                if model_type == "linear-svm"
                else None
            ),
            "selection_rule": (
                "highest MAcc across feature-set and SVM C candidates; ties "
                "favor the first candidate in the supplied order"
                if model_type == "linear-svm"
                else "highest MAcc over concatenated inner held-out predictions"
            ),
            "outer_folds": outer_fold_results,
        },
        "evaluation": {
            "protocol": "nested leave-one-source-out",
            "folds": len(unique_sources),
            "float": _prediction_report(labels, float_predictions, sources),
            "int8": _prediction_report(labels, quantized_predictions, sources),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "evaluation.json").open("w", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate float and INT8 PCG classifiers by held-out source."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache", type=Path, default=Path("results/features.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--exclude-sources",
        nargs="+",
        default=[],
        help="Source folders to exclude, e.g. training-f",
    )
    parser.add_argument(
        "--feature-set",
        choices=(
            "all",
            "mfcc",
            "mfcc-plus-temporal",
            "mfcc-plus-spectral",
            "mfcc-plus-signal",
        ),
        default="all",
        help="Feature representation(s) to evaluate (default: all four ablations)",
    )
    parser.add_argument(
        "--nested-selection",
        action="store_true",
        help="Select among all feature sets inside each held-out-source fold",
    )
    parser.add_argument(
        "--tune-threshold",
        action="store_true",
        help="Tune float and INT8 decision thresholds inside nested folds",
    )
    parser.add_argument(
        "--source-weighting",
        choices=("record", "source-class"),
        default="record",
        help=(
            "Nested-fold training weights: record (default) or equal "
            "source/class groups"
        ),
    )
    parser.add_argument(
        "--model",
        choices=("logistic", "linear-svm"),
        default="logistic",
        help="Classifier to evaluate (default: logistic)",
    )
    parser.add_argument(
        "--svm-c-values",
        type=float,
        nargs="+",
        help="Candidate C values selected inside nested folds for the linear SVM",
    )
    args = parser.parse_args()
    if args.svm_c_values is not None:
        if not args.nested_selection or args.model != "linear-svm":
            parser.error(
                "--svm-c-values requires --nested-selection --model linear-svm"
            )
        if any(
            not math.isfinite(value) or value <= 0
            for value in args.svm_c_values
        ):
            parser.error("--svm-c-values must contain finite positive numbers")
        if len(set(args.svm_c_values)) != len(args.svm_c_values):
            parser.error("--svm-c-values must not contain duplicates")

    feature_sets, labels, sources = load_or_extract_features(
        args.data_root, args.cache
    )
    unknown_sources = sorted(set(args.exclude_sources) - set(sources.tolist()))
    if unknown_sources:
        parser.error(
            "Unknown source(s): "
            + ", ".join(unknown_sources)
            + ". Available sources: "
            + ", ".join(sorted(np.unique(sources).tolist()))
        )
    keep = ~np.isin(sources, args.exclude_sources)
    if not np.any(keep):
        parser.error("Excluding these sources leaves no recordings to evaluate")
    labels, sources = labels[keep], sources[keep]
    if args.nested_selection:
        if args.feature_set != "all":
            parser.error("--nested-selection requires --feature-set all")
        result = run_nested_evaluation(
            {name: features[keep] for name, features in feature_sets.items()},
            labels,
            sources,
            args.output_dir,
            seed=args.seed,
            tune_threshold=args.tune_threshold,
            source_weighting=args.source_weighting,
            model_type=args.model,
            svm_c_values=args.svm_c_values,
        )
        print(json.dumps(result, indent=2))
        return 0
    if args.tune_threshold:
        parser.error("--tune-threshold requires --nested-selection")
    if args.source_weighting != "record":
        parser.error("--source-weighting requires --nested-selection")
    if args.model == "linear-svm" and args.feature_set == "all":
        parser.error(
            "Non-nested SVM measurement requires one explicit --feature-set"
        )
    selected_sets = (
        list(feature_sets)
        if args.feature_set == "all"
        else [args.feature_set.replace("-", "_")]
    )
    for feature_name in selected_sets:
        features = feature_sets[feature_name][keep]
        result = run_evaluation(
            features,
            labels,
            sources,
            args.output_dir / feature_name,
            seed=args.seed,
            feature_set=feature_name,
            model_type=args.model,
        )
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
