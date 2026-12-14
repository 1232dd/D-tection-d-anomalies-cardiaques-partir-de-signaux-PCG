"""Run source-wise PCG baseline and INT8 evaluation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from pcg_project.dataset import load_recordings
from pcg_project.features import FEATURE_VERSION, extract_recording_features
from pcg_project.metrics import binary_metrics
from pcg_project.model import (
    make_float_model,
    quantize_model,
    save_float_model,
    save_quantized_model,
)


def load_or_extract_features(data_root: Path, cache_path: Path):
    """Load a compatible feature cache, or extract and save it once."""
    recordings = load_recordings(data_root)
    record_ids = np.asarray([record.record_id for record in recordings])
    sources = np.asarray([record.source for record in recordings])
    labels = np.asarray([record.label for record in recordings], dtype=np.int64)

    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            cache_is_compatible = (
                int(cache["feature_version"]) == FEATURE_VERSION
                and np.array_equal(cache["record_ids"], record_ids)
                and np.array_equal(cache["sources"], sources)
                and np.array_equal(cache["labels"], labels)
            )
            if cache_is_compatible:
                return cache["features"].astype(np.float32, copy=False), labels, sources

    features = np.empty((len(recordings), 2 * 13), dtype=np.float32)
    for index, recording in enumerate(recordings, start=1):
        features[index - 1] = extract_recording_features(recording.path)
        if index % 250 == 0 or index == len(recordings):
            print(f"Extracted features for {index}/{len(recordings)} recordings")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        feature_version=np.asarray(FEATURE_VERSION, dtype=np.int64),
        record_ids=record_ids,
        sources=sources,
        labels=labels,
        features=features,
    )
    return features, labels, sources


def _measure_latency(predict, features: np.ndarray, repeats: int = 20) -> float:
    """Return mean per-record prediction latency after a warm-up call."""
    predict(features[: min(16, len(features))])
    started = time.perf_counter()
    predicted_count = 0
    for _ in range(repeats):
        predict(features)
        predicted_count += len(features)
    return (time.perf_counter() - started) / predicted_count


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
        }
    return report


def run_evaluation(
    features: np.ndarray,
    labels: np.ndarray,
    sources: np.ndarray,
    output_dir: Path,
    seed: int = 42,
):
    """Evaluate every source once as a held-out domain, then fit final models."""
    if len(np.unique(sources)) < 2:
        raise ValueError("At least two source datasets are needed for evaluation")
    if not np.array_equal(np.unique(labels), np.array([0, 1])):
        raise ValueError("Evaluation requires both normal and abnormal labels")

    float_predictions = np.empty_like(labels)
    quantized_predictions = np.empty_like(labels)
    for source in sorted(np.unique(sources).tolist()):
        test_mask = sources == source
        train_mask = ~test_mask
        if not np.array_equal(np.unique(labels[train_mask]), np.array([0, 1])):
            raise ValueError(
                f"Training data without source {source} does not contain both classes"
            )

        float_model = make_float_model(seed)
        float_model.fit(features[train_mask], labels[train_mask])
        quantized_model = quantize_model(float_model)
        float_predictions[test_mask] = float_model.predict(features[test_mask])
        quantized_predictions[test_mask] = quantized_model.predict(
            features[test_mask]
        )

    float_metrics = binary_metrics(labels, float_predictions)
    quantized_metrics = binary_metrics(labels, quantized_predictions)
    float_report = {
        "sensitivity": float_metrics.sensitivity,
        "specificity": float_metrics.specificity,
        "macc": float_metrics.macc,
        "f1": float(f1_score(labels, float_predictions, zero_division=0)),
        "per_source": _source_metrics(labels, float_predictions, sources),
    }
    quantized_report = {
        "sensitivity": quantized_metrics.sensitivity,
        "specificity": quantized_metrics.specificity,
        "macc": quantized_metrics.macc,
        "f1": float(f1_score(labels, quantized_predictions, zero_division=0)),
        "per_source": _source_metrics(labels, quantized_predictions, sources),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    final_float_model = make_float_model(seed)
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
    feature_count = int(features.shape[1])
    float_state_bytes = (3 * feature_count + 1) * np.dtype(np.float32).itemsize
    int8_state_bytes = (
        2 * feature_count * np.dtype(np.float32).itemsize
        + feature_count * np.dtype(np.int8).itemsize
        + 2 * np.dtype(np.float32).itemsize
    )
    result = {
        "dataset": {
            "recordings": int(len(labels)),
            "normal": int(np.count_nonzero(labels == 0)),
            "abnormal": int(np.count_nonzero(labels == 1)),
            "sources": sorted(np.unique(sources).tolist()),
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
            "latency_measured_on": "current host CPU; not an embedded target",
        },
    }
    with (output_dir / "evaluation.json").open("w", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate float and INT8 PCG baselines by held-out source."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache", type=Path, default=Path("results/features.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    features, labels, sources = load_or_extract_features(
        args.data_root, args.cache
    )
    result = run_evaluation(
        features, labels, sources, args.output_dir, seed=args.seed
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
