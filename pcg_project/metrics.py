"""Evaluation metrics for binary normal/abnormal PCG classification."""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class BinaryMetrics:
    """Confusion counts and class-balanced metrics for a binary classifier."""

    true_positive: int
    true_negative: int
    false_positive: int
    false_negative: int
    sensitivity: float
    specificity: float
    macc: float

    def confusion_matrix(self) -> dict[str, dict[str, int]]:
        """Return counts with true classes as rows and predictions as columns."""
        return {
            "true_normal": {
                "predicted_normal": int(self.true_negative),
                "predicted_abnormal": int(self.false_positive),
            },
            "true_abnormal": {
                "predicted_normal": int(self.false_negative),
                "predicted_abnormal": int(self.true_positive),
            },
        }


def binary_metrics(
    y_true: Iterable[int], y_pred: Iterable[int]
) -> BinaryMetrics:
    """Calculate sensitivity, specificity and MAcc; abnormal is the positive class.

    Labels must be 0 (normal) or 1 (abnormal). Both classes must be present in
    ``y_true`` so that sensitivity and specificity are defined.
    """
    true_labels = list(y_true)
    predicted_labels = list(y_pred)

    if not true_labels:
        raise ValueError("y_true and y_pred must contain at least one label")
    if len(true_labels) != len(predicted_labels):
        raise ValueError("y_true and y_pred must have the same length")
    if any(label not in (0, 1) for label in true_labels + predicted_labels):
        raise ValueError("labels must be binary: 0 (normal) or 1 (abnormal)")

    true_positive = sum(
        actual == 1 and predicted == 1
        for actual, predicted in zip(true_labels, predicted_labels)
    )
    true_negative = sum(
        actual == 0 and predicted == 0
        for actual, predicted in zip(true_labels, predicted_labels)
    )
    false_positive = sum(
        actual == 0 and predicted == 1
        for actual, predicted in zip(true_labels, predicted_labels)
    )
    false_negative = sum(
        actual == 1 and predicted == 0
        for actual, predicted in zip(true_labels, predicted_labels)
    )

    positive_count = true_positive + false_negative
    negative_count = true_negative + false_positive
    if positive_count == 0 or negative_count == 0:
        raise ValueError(
            "y_true must contain both classes to calculate MAcc"
        )

    sensitivity = true_positive / positive_count
    specificity = true_negative / negative_count
    return BinaryMetrics(
        true_positive=true_positive,
        true_negative=true_negative,
        false_positive=false_positive,
        false_negative=false_negative,
        sensitivity=sensitivity,
        specificity=specificity,
        macc=(sensitivity + specificity) / 2,
    )
