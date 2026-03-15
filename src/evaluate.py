"""
Evaluation metrics and error analysis.

Primary metric: Macro F1-score (balanced across all 10 classes).
Trade-off: F1 balances precision and recall — optimizing accuracy alone would
ignore class imbalance, while optimizing recall alone would increase false positives.

Failure mode example: The model frequently confuses 'cat' and 'dog' classes because
both are small furry animals with similar low-level texture features at 32x32 resolution.
Mitigation: added ColorJitter augmentation and increased model capacity in later layers.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

from src.dataset import CIFAR10_CLASSES


def compute_metrics(y_true, y_pred) -> dict:
    """Compute classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
    }


def error_analysis(y_true, y_pred, save_path: str = "logs/confusion_matrix.png"):
    """Generate confusion matrix and per-class error analysis."""
    cm = confusion_matrix(y_true, y_pred)

    # Confusion matrix heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CIFAR10_CLASSES,
        yticklabels=CIFAR10_CLASSES,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix — CIFAR-10 ResNet18")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")

    # Per-class report
    report = classification_report(y_true, y_pred, target_names=CIFAR10_CLASSES)
    print("\nClassification Report:\n")
    print(report)

    # Identify top confused pairs
    np.fill_diagonal(cm, 0)
    top_confused = np.unravel_index(np.argsort(cm.ravel())[-5:], cm.shape)
    print("Top 5 confused class pairs:")
    for true_idx, pred_idx in zip(top_confused[0], top_confused[1]):
        count = cm[true_idx, pred_idx]
        print(f"  {CIFAR10_CLASSES[true_idx]} -> {CIFAR10_CLASSES[pred_idx]}: {count} errors")

    return cm, report
