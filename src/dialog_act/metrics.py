"""Accuracy, macro F1 and per-label scores of predicted label sequences."""

from __future__ import annotations

import numpy as np


def confusion_matrix(gold, predicted, n_labels):
    """Counts of ``(gold label, predicted label)`` over flat sequences of label ids."""
    gold = np.asarray(gold, dtype=np.int64)
    predicted = np.asarray(predicted, dtype=np.int64)
    if gold.shape != predicted.shape:
        raise ValueError(f"{gold.size} gold labels but {predicted.size} predictions")
    counts = np.bincount(gold * n_labels + predicted, minlength=n_labels * n_labels)
    return counts.reshape(n_labels, n_labels)


def per_label_scores(matrix):
    """Precision, recall, F1 and support of every label, as arrays indexed by label id."""
    matrix = np.asarray(matrix, dtype=np.float64)
    correct = np.diag(matrix)
    support = matrix.sum(axis=1)
    n_predicted = matrix.sum(axis=0)
    precision = np.divide(correct, n_predicted, out=np.zeros_like(correct), where=n_predicted > 0)
    recall = np.divide(correct, support, out=np.zeros_like(correct), where=support > 0)
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(correct), where=total > 0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support.astype(np.int64)}


def evaluate(gold_dialogues, predicted_dialogues, n_labels):
    """Scores of predictions for a list of dialogues, each a list of label ids.

    ``accuracy`` is the share of utterances labelled correctly. ``macro_f1`` is the unweighted
    mean F1 of the labels that occur in the gold data: a label that the split does not contain
    has no recall and would count as zero however good the model is. ``n_labels_scored`` is the
    number of labels in that mean.
    """
    gold = [label for dialogue in gold_dialogues for label in dialogue]
    predicted = [label for dialogue in predicted_dialogues for label in dialogue]
    matrix = confusion_matrix(gold, predicted, n_labels)
    scores = per_label_scores(matrix)
    present = scores["support"] > 0
    return {
        "accuracy": float(np.diag(matrix).sum() / max(matrix.sum(), 1)),
        "macro_f1": float(scores["f1"][present].mean()) if present.any() else 0.0,
        "n_utterances": int(matrix.sum()),
        "n_labels_scored": int(present.sum()),
        "per_label": scores,
    }
