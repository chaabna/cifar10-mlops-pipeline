"""
Unit tests for evaluation metrics.
"""
import pytest
from src.evaluate import compute_metrics


class TestMetrics:

    def test_perfect_predictions(self):
        y_true = [0, 1, 2, 3, 4]
        y_pred = [0, 1, 2, 3, 4]
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["accuracy"] == 1.0
        assert metrics["f1_macro"] == 1.0

    def test_worst_predictions(self):
        y_true = [0, 0, 0, 0]
        y_pred = [1, 1, 1, 1]
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["accuracy"] == 0.0

    def test_metric_keys(self):
        y_true = [0, 1, 2]
        y_pred = [0, 1, 0]
        metrics = compute_metrics(y_true, y_pred)
        expected_keys = {"accuracy", "f1_macro", "precision_macro", "recall_macro"}
        assert set(metrics.keys()) == expected_keys
