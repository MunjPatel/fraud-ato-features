"""
Evaluation metrics for rare-event (ATO) detection.

Metrics
-------
precision_at_k   : fraction of ATO events in the top-k scored predictions
recall_at_k      : fraction of all ATO events captured in the top-k predictions
pr_auc           : area under the precision-recall curve (= average precision)
evaluate_model   : convenience wrapper returning all metrics in a dict
compute_lift     : compare ATO model against a baseline model
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


# ── individual metrics ────────────────────────────────────────────────────────

def precision_at_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int,
) -> float:
    """Fraction of positive labels in the top-*k* highest-scored examples."""
    if k <= 0 or len(scores) == 0:
        return 0.0
    k = min(k, len(scores))
    top_k_idx = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true[top_k_idx]))


def recall_at_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int,
) -> float:
    """Fraction of all positive labels captured in the top-*k* predictions."""
    n_pos = int(y_true.sum())
    if k <= 0 or n_pos == 0:
        return 0.0
    k = min(k, len(scores))
    top_k_idx = np.argsort(scores)[::-1][:k]
    return float(np.sum(y_true[top_k_idx]) / n_pos)


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under the precision-recall curve (sklearn average_precision_score)."""
    return float(average_precision_score(y_true, scores))


def get_pr_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (precision, recall, thresholds) arrays for plotting."""
    return precision_recall_curve(y_true, scores)


# ── convenience wrapper ───────────────────────────────────────────────────────

DEFAULT_K_VALUES: List[int] = [50, 100, 200, 500, 1_000]


def evaluate_model(
    y_true: np.ndarray,
    scores: np.ndarray,
    name: str,
    k_values: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Evaluate a model and return a result dict.

    Keys starting with ``_`` hold raw arrays for plotting; they are stripped
    when serialising to JSON.
    """
    if k_values is None:
        k_values = DEFAULT_K_VALUES

    result: Dict[str, Any] = {
        "name": name,
        "pr_auc": pr_auc(y_true, scores),
        "_y_true": y_true,
        "_scores": scores,
    }
    for k in k_values:
        result[f"precision@{k}"] = precision_at_k(y_true, scores, k)
        result[f"recall@{k}"]    = recall_at_k(y_true, scores, k)

    return result


def serialisable(result: Dict[str, Any]) -> Dict[str, Any]:
    """Strip private array fields so the dict is JSON-serialisable."""
    return {k: v for k, v in result.items() if not k.startswith("_")}


# ── lift ──────────────────────────────────────────────────────────────────────

def compute_lift(
    ato_result: Dict[str, Any],
    baseline_result: Dict[str, Any],
) -> Dict[str, float]:
    """Return element-wise lift of *ato_result* over *baseline_result*."""
    lift: Dict[str, float] = {
        "pr_auc_lift": ato_result["pr_auc"] / max(baseline_result["pr_auc"], 1e-9),
    }
    for key in ato_result:
        if key.startswith("precision@"):
            base_val = baseline_result.get(key, 1e-9)
            lift[f"{key}_lift"] = ato_result[key] / max(base_val, 1e-9)
    return lift
