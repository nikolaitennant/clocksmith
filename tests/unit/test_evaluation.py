import json

import numpy as np
import pytest

from clocksmith.evaluation import (
    baseline_metrics,
    classification_metrics,
    regression_metrics,
    summarise_targets,
)

CLASSES = ("5", "30", "50", "70")


def one_hot(indices, n_classes=4):
    return np.eye(n_classes)[np.asarray(indices)]


def test_perfect_predictions():
    y = np.array([0, 1, 2, 3, 0, 1])
    scores = classification_metrics(y, one_hot(y), CLASSES)
    assert scores["accuracy"] == scores["f1"] == scores["auc"] == 1.0
    assert scores["confusion_matrix"] == [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def test_confusion_matrix_rows_are_true_classes():
    y_true = np.array([0, 0, 0, 1])
    y_pred = np.array([0, 1, 1, 1])
    matrix = classification_metrics(y_true, one_hot(y_pred), CLASSES)["confusion_matrix"]
    assert matrix[0][:2] == [1, 2]
    assert matrix[1][:2] == [0, 1]


def test_macro_scores_match_a_hand_calculation():
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    y_pred = np.array([0, 0, 1, 0, 2, 2, 3, 2])
    scores = classification_metrics(y_true, one_hot(y_pred), CLASSES)
    precision = np.mean([2 / 3, 1, 2 / 3, 1])
    recall = np.mean([1, 1 / 2, 1, 1 / 2])
    assert scores["accuracy"] == 6 / 8
    assert scores["precision"] == pytest.approx(precision)
    assert scores["recall"] == pytest.approx(recall)
    assert scores["per_class"]["30"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
        "support": 2,
    }


def test_a_class_with_no_cells_does_not_count_as_a_score_of_zero():
    y = np.array([0, 1, 2, 0, 1, 2])
    scores = classification_metrics(y, one_hot(y), CLASSES)
    assert scores["f1"] == scores["precision"] == scores["recall"] == 1.0
    assert scores["auc"] == 1.0
    assert scores["per_class"]["70"]["support"] == 0


def test_predicting_an_absent_class_is_still_penalised():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 3, 1, 1])
    scores = classification_metrics(y_true, one_hot(y_pred), CLASSES)
    assert scores["precision"] == pytest.approx(np.mean([1, 1, 0]))


def test_auc_needs_two_classes_with_cells():
    y = np.zeros(5, dtype=int)
    assert classification_metrics(y, one_hot(y), CLASSES)["auc"] is None


def test_binary_auc_follows_the_class_columns():
    rng = np.random.default_rng(0)
    y = rng.integers(2, size=200)
    p_second = np.clip(0.5 + 0.4 * (y - 0.5) + rng.normal(0, 0.1, 200), 0.01, 0.99)
    scores = classification_metrics(y, np.column_stack([1 - p_second, p_second]), ("5", "30"))
    assert scores["auc"] > 0.95


def test_regression_metrics():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    scores = regression_metrics(y_true, y_true + 1.0)
    assert scores["mse"] == scores["rmse"] == scores["mae"] == 1.0
    assert scores["pearson_r"] == pytest.approx(1.0)
    assert scores["r2"] == pytest.approx(1 - 4 / 5)


def test_constant_predictions_have_no_correlation():
    scores = regression_metrics(np.array([1.0, 2.0, 3.0]), np.full(3, 23.7, dtype=np.float32))
    assert scores["pearson_r"] is None


def test_baselines_come_from_training_frequencies():
    train = np.array([0] * 70 + [1] * 30)
    targets = summarise_targets(train, "classification", 2)
    y_true = np.array([0] * 50 + [1] * 50)

    baselines = baseline_metrics(targets, y_true, "classification", ("5", "30"))

    assert baselines["majority_class"]["accuracy"] == 0.5
    assert baselines["majority_class"]["confusion_matrix"] == [[50, 0], [50, 0]]
    drawn = np.array(baselines["class_prior"]["confusion_matrix"]).sum(axis=0)
    assert 55 < drawn[0] < 85


def test_regression_baselines_are_valid_json():
    targets = summarise_targets(np.array([1.0, 2.0, 9.0]), "regression", None)
    baselines = baseline_metrics(targets, np.array([2.0, 4.0]), "regression", None)
    assert baselines["mean"]["mae"] == pytest.approx(1.0)
    assert baselines["median"]["mae"] == pytest.approx(1.0)
    json.loads(json.dumps(baselines, allow_nan=False))
