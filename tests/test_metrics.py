import numpy as np
import pytest

from dialog_act.metrics import confusion_matrix, evaluate, per_label_scores


def test_confusion_matrix_counts_gold_rows_and_predicted_columns():
    matrix = confusion_matrix([0, 0, 1, 2], [0, 1, 1, 1], n_labels=3)
    assert matrix.tolist() == [[1, 1, 0], [0, 1, 0], [0, 1, 0]]
    with pytest.raises(ValueError):
        confusion_matrix([0, 1], [0], n_labels=2)


def test_per_label_scores():
    scores = per_label_scores(confusion_matrix([0, 0, 1, 2], [0, 1, 1, 1], n_labels=3))
    np.testing.assert_allclose(scores["precision"], [1.0, 1 / 3, 0.0])
    np.testing.assert_allclose(scores["recall"], [0.5, 1.0, 0.0])
    np.testing.assert_allclose(scores["f1"], [2 / 3, 0.5, 0.0])
    assert scores["support"].tolist() == [2, 1, 1]


def test_evaluate_scores_dialogues_of_different_lengths():
    result = evaluate([[0, 0], [1, 2]], [[0, 1], [1, 1]], n_labels=3)
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["macro_f1"] == pytest.approx((2 / 3 + 0.5 + 0.0) / 3)
    assert result["n_utterances"] == 4
    assert result["n_labels_scored"] == 3


def test_macro_f1_leaves_out_labels_absent_from_the_gold_data():
    # Label 2 never occurs in the gold labels, label 3 is neither gold nor predicted.
    result = evaluate([[0, 1, 1]], [[0, 1, 2]], n_labels=4)
    assert result["n_labels_scored"] == 2
    assert result["macro_f1"] == pytest.approx((1.0 + 2 / 3) / 2)
    assert result["per_label"]["support"].tolist() == [1, 2, 0, 0]


def test_perfect_predictions():
    result = evaluate([[0, 1], [2]], [[0, 1], [2]], n_labels=3)
    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
