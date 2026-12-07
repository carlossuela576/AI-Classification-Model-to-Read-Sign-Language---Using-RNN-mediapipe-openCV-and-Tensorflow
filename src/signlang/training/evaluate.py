"""Evaluation: accuracy, per-class report and confusion matrix."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def evaluate(model, X_test, y_test, labels: Optional[Sequence[str]] = None,
             show: bool = False, plot_path: Optional[str] = None) -> dict:
    from sklearn.metrics import classification_report, confusion_matrix

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    classes = sorted(set(map(int, y_test)) | set(map(int, y_pred)))
    names = [labels[i] if labels and i < len(labels) else str(i) for i in classes]
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    report = classification_report(y_test, y_pred, labels=classes, target_names=names,
                                   output_dict=True, zero_division=0)
    if show or plot_path:
        _plot_confusion(cm, names, show, plot_path)
    if show:
        print(classification_report(y_test, y_pred, labels=classes,
                                    target_names=names, zero_division=0))
    return {"accuracy": float((y_pred == y_test).mean()),
            "report": report, "confusion_matrix": cm.tolist(), "classes": names}


def _plot_confusion(cm, names, show, path):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="g", xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    if path:
        fig.savefig(path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
