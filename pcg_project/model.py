"""Linear classifiers and dynamic INT8 quantization helpers."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


@dataclass(frozen=True)
class QuantizedLinearModel:
    """Standardized binary linear classifier with INT8 inputs and weights."""

    feature_mean: np.ndarray
    feature_scale: np.ndarray
    weight_int8: np.ndarray
    weight_scale: float
    intercept: float

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        """Return decision scores using integer dot products and float scaling."""
        features = np.asarray(features, dtype=np.float32)
        standardized = (features - self.feature_mean) / self.feature_scale
        row_max = np.max(np.abs(standardized), axis=1, keepdims=True)
        input_scale = np.where(row_max > 0, row_max / 127.0, 1.0)
        input_int8 = np.clip(
            np.rint(standardized / input_scale), -127, 127
        ).astype(np.int8)

        accumulators = input_int8.astype(np.int32) @ self.weight_int8.astype(
            np.int32
        )
        scores = (
            accumulators.astype(np.float32) * input_scale[:, 0]
            * self.weight_scale
            + self.intercept
        )
        return scores

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict labels with the default zero-score decision threshold."""
        return (self.decision_function(features) >= 0).astype(np.int64)


def make_float_model(
    seed: int = 42, class_weight: Optional[str] = "balanced"
):
    """Create a reproducible logistic-regression model."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight=class_weight,
            max_iter=2000,
            random_state=seed,
        ),
    )


def make_linear_svm_model(
    seed: int = 42,
    class_weight: Optional[str] = "balanced",
    c: float = 1.0,
):
    """Create a reproducible linear support-vector classifier."""
    return make_pipeline(
        StandardScaler(),
        LinearSVC(
            C=c,
            class_weight=class_weight,
            max_iter=5000,
            random_state=seed,
            dual="auto",
        ),
    )


def _get_binary_linear_classifier(model):
    classifier = model.steps[-1][1]
    if not hasattr(classifier, "coef_") or not hasattr(
        classifier, "intercept_"
    ):
        raise ValueError("Only a fitted linear classifier is supported")
    if classifier.coef_.shape[0] != 1:
        raise ValueError("Only fitted binary linear classifiers are supported")
    return classifier


def quantize_model(model) -> QuantizedLinearModel:
    """Quantize a fitted binary linear model's weights symmetrically to INT8."""
    scaler = model.named_steps["standardscaler"]
    classifier = _get_binary_linear_classifier(model)

    weights = classifier.coef_[0].astype(np.float32)
    weight_max = float(np.max(np.abs(weights)))
    weight_scale = weight_max / 127.0 if weight_max > 0 else 1.0
    weight_int8 = np.clip(np.rint(weights / weight_scale), -127, 127).astype(
        np.int8
    )
    return QuantizedLinearModel(
        feature_mean=scaler.mean_.astype(np.float32),
        feature_scale=scaler.scale_.astype(np.float32),
        weight_int8=weight_int8,
        weight_scale=weight_scale,
        intercept=float(classifier.intercept_[0]),
    )


def save_float_model(model, path) -> None:
    """Save only the numerical state needed to reproduce float inference."""
    scaler = model.named_steps["standardscaler"]
    classifier = _get_binary_linear_classifier(model)
    np.savez_compressed(
        path,
        feature_mean=scaler.mean_.astype(np.float32),
        feature_scale=scaler.scale_.astype(np.float32),
        weight=classifier.coef_[0].astype(np.float32),
        intercept=classifier.intercept_.astype(np.float32),
    )


def save_quantized_model(model: QuantizedLinearModel, path) -> None:
    """Save the numerical state needed for quantized integer-dot inference."""
    np.savez_compressed(
        path,
        feature_mean=model.feature_mean,
        feature_scale=model.feature_scale,
        weight_int8=model.weight_int8,
        weight_scale=np.asarray(model.weight_scale, dtype=np.float32),
        intercept=np.asarray(model.intercept, dtype=np.float32),
    )
