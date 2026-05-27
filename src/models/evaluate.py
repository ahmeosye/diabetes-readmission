"""Model evaluation: overall metrics and sliced metrics by sensitive features."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.15,
    X_test_raw: pd.DataFrame | None = None,
    slice_cols: list[str] | None = None,
) -> dict:
    """Compute overall and sliced evaluation metrics.

    Args:
        pipeline: fitted sklearn Pipeline
        X_test: test features (no identifier columns)
        y_test: test labels
        threshold: decision threshold for binary classification
        X_test_raw: raw test features including sensitive columns (for slicing)
        slice_cols: column names to slice metrics by

    Returns:
        dict with overall metrics and per-slice metrics
    """
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    overall = _compute_metrics(y_test, y_pred, y_prob, threshold)
    print_metrics_summary(overall)

    sliced = {}
    if X_test_raw is not None and slice_cols:
        for col in slice_cols:
            if col not in X_test_raw.columns:
                continue
            sliced[col] = {}
            for group_val in sorted(X_test_raw[col].dropna().unique()):
                mask = X_test_raw[col] == group_val
                if mask.sum() < 20:
                    continue
                group_metrics = _compute_metrics(
                    y_test[mask], y_pred[mask], y_prob[mask], threshold
                )
                group_metrics["n"] = int(mask.sum())
                group_metrics["positive_rate"] = float(y_test[mask].mean())
                sliced[col][str(group_val)] = group_metrics

    return {"overall": overall, "sliced": sliced}


def _compute_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict:
    """Compute AUROC, AUPRC, Brier score, and confusion matrix components."""
    if len(np.unique(y_true)) < 2:
        return {
            "roc_auc": None,
            "average_precision": None,
            "brier_score": None,
            "threshold": threshold,
        }

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "threshold": threshold,
        "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def print_metrics_summary(metrics: dict) -> None:
    print("\n=== Evaluation Results ===")
    print(f"  AUROC            : {metrics.get('roc_auc', 'N/A'):.4f}")
    print(f"  AUPRC            : {metrics.get('average_precision', 'N/A'):.4f}")
    print(f"  Brier score      : {metrics.get('brier_score', 'N/A'):.4f}")
    print(f"  Threshold        : {metrics.get('threshold', 'N/A')}")
    print(f"  Precision@thresh : {metrics.get('precision', 'N/A'):.4f}")
    print(f"  Recall@thresh    : {metrics.get('recall', 'N/A'):.4f}")
    cm = {k: metrics.get(k) for k in ["tp", "fp", "tn", "fn"]}
    print(f"  Confusion matrix : TP={cm['tp']} FP={cm['fp']} TN={cm['tn']} FN={cm['fn']}")
