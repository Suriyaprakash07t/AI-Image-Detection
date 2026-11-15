from __future__ import annotations

from typing import Any

import numpy as np


def confusion_matrix_from_predictions(y_true: list[int], y_pred: list[int], num_classes: int = 2) -> np.ndarray:
    """Build a confusion matrix for binary classification."""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    for actual, predicted in zip(y_true, y_pred):
        if 0 <= actual < num_classes and 0 <= predicted < num_classes:
            matrix[actual, predicted] += 1

    return matrix


def compute_binary_metrics(confusion: np.ndarray) -> dict[str, float]:
    """Compute accuracy, precision, recall, and F1 from a confusion matrix."""
    tp = int(confusion[1, 1])
    tn = int(confusion[0, 0])
    fp = int(confusion[0, 1])
    fn = int(confusion[1, 0])

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
    }


def summarize_epoch_metrics(y_true: list[int], y_pred: list[int], num_classes: int = 2) -> dict[str, Any]:
    """Return confusion matrix and scalar metrics for an epoch or validation pass."""
    matrix = confusion_matrix_from_predictions(y_true, y_pred, num_classes=num_classes)
    metrics = compute_binary_metrics(matrix)
    metrics["confusion_matrix"] = matrix
    return metrics
