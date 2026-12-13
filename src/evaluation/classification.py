"""Shared metrics for single-label classification experiments."""

from __future__ import annotations

from numbers import Integral
from typing import Sequence, TypedDict, Union


Label = Union[int, str]


class ClassMetrics(TypedDict):
    label: Label
    precision: float
    recall: float
    f1: float
    support: int


class ClassificationMetrics(TypedDict):
    accuracy: float
    macro_f1: float
    weighted_f1: float
    labels: list[Label]
    per_class: list[ClassMetrics]
    confusion_matrix: list[list[int]]


def _normalize_label(label: Label) -> Label:
    if isinstance(label, Integral) and not isinstance(label, bool):
        return int(label)
    if isinstance(label, str):
        return str(label)
    raise ValueError(f"Expected an integer ID or string label, got {label!r}.")


def evaluate_classification(
    y_true: Sequence[Label],
    y_pred: Sequence[Label],
    labels: Sequence[Label],
) -> ClassificationMetrics:
    """Score labels already aligned by sample_id in the evaluation pipeline.

    Pass the dataset's declared labels in manifest order. The confusion matrix
    uses that order for gold rows and predicted columns. Macro-F1 averages all
    declared classes, and weighted F1 uses gold support as the weight. A metric
    with a zero denominator is 0.0. Scores are fractions in [0, 1].

    Raise ValueError for empty batches, unequal lengths, duplicate labels,
    unsupported label types (including booleans), or labels outside the mapping.
    """
    if any(isinstance(values, (str, bytes)) for values in (y_true, y_pred, labels)):
        raise ValueError("Provide sequences of labels for y_true, y_pred and labels.")
    sample_count = len(y_true)
    if sample_count == 0:
        raise ValueError("Provide at least one labeled sample.")
    if sample_count != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    label_order = [_normalize_label(label) for label in labels]
    if not label_order:
        raise ValueError("Provide at least one declared label.")
    label_index = {label: index for index, label in enumerate(label_order)}
    if len(label_index) != len(label_order):
        raise ValueError("Declared labels must be unique.")

    confusion_matrix = [[0] * len(label_order) for _ in label_order]
    for gold, prediction in zip(y_true, y_pred):
        try:
            gold_index = label_index[_normalize_label(gold)]
            predicted_index = label_index[_normalize_label(prediction)]
        except KeyError as error:
            raise ValueError(f"Label {error.args[0]!r} is outside the declared mapping.") from error
        confusion_matrix[gold_index][predicted_index] += 1

    gold_counts = [sum(row) for row in confusion_matrix]
    predicted_counts = [sum(column) for column in zip(*confusion_matrix)]
    per_class: list[ClassMetrics] = []
    correct_predictions = 0
    for index, label in enumerate(label_order):
        true_positives = confusion_matrix[index][index]
        correct_predictions += true_positives
        support = gold_counts[index]
        predicted_count = predicted_counts[index]
        f1_denominator = support + predicted_count
        per_class.append({
            "label": label,
            "precision": true_positives / predicted_count if predicted_count else 0.0,
            "recall": true_positives / support if support else 0.0,
            "f1": 2 * true_positives / f1_denominator if f1_denominator else 0.0,
            "support": support,
        })

    return {
        "accuracy": correct_predictions / sample_count,
        "macro_f1": sum(item["f1"] for item in per_class) / len(label_order),
        "weighted_f1": sum(item["f1"] * item["support"] for item in per_class) / sample_count,
        "labels": label_order,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix,
    }
