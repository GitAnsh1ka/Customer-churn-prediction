from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_probabilities(y_true, probabilities, threshold: float = 0.5) -> dict:
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
        "classification_report": classification_report(y_true, predictions, output_dict=True, zero_division=0),
    }


def compare_models(fitted_models: dict, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[pd.DataFrame, dict]:
    results = {}
    rows = []
    for name, model in fitted_models.items():
        probabilities = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_probabilities(y_test, probabilities)
        results[name] = metrics
        rows.append({"model": name, **{k: v for k, v in metrics.items() if isinstance(v, float)}})
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False), results


def threshold_table(y_true, probabilities, thresholds=None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.arange(0.20, 0.81, 0.02)
    rows = []
    for threshold in thresholds:
        metrics = evaluate_probabilities(y_true, probabilities, threshold=float(threshold))
        rows.append({k: metrics[k] for k in ["threshold", "precision", "recall", "f1", "accuracy"]})
    return pd.DataFrame(rows)

