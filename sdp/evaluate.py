"""Metrik hesaplama ve grafik üretimi."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # ekran olmayan ortamlarda da çalışsın
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def compute_metrics(y_true, y_pred, y_score) -> dict:
    """Test kümesi ölçütlerini döndürür (pozitif sınıf: hatalı modül)."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_score),
    }


def plot_confusion_matrices(y_true, predictions: dict, path: Path) -> None:
    """Dört modelin karmaşıklık matrisini tek görselde kaydeder."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (name, y_pred) in zip(axes.ravel(), predictions.items()):
        display = ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred),
                                         display_labels=["Non-defective", "Defective"])
        display.plot(ax=ax, colorbar=False, values_format="d")
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_metrics(results: pd.DataFrame, path: Path) -> None:
    """Modellerin ölçütlerini çubuk grafikle karşılaştırır."""
    columns = ["Precision", "Recall", "F1-score", "ROC-AUC"]
    ax = results.set_index("Model")[columns].plot(kind="bar", figsize=(10, 5),
                                                  ylim=(0, 1), rot=15)
    ax.set_ylabel("Score")
    ax.set_title("JM1 Software Defect Prediction - Test Metrics")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
