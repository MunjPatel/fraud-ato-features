"""
Model training for ATO feature lab.

Models
------
Baseline  : LogisticRegression on [amount] only — the straw-man
ATO LR    : LogisticRegression on the full ATO feature set
ATO LGBM  : LightGBM classifier (preferred when available)
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    HAS_LGBM: bool = True
except ImportError:
    HAS_LGBM = False


# ── typing ────────────────────────────────────────────────────────────────────

@runtime_checkable
class Classifier(Protocol):
    def fit(self, X: Any, y: Any) -> "Classifier": ...
    def predict_proba(self, X: Any) -> np.ndarray: ...


# ── LogisticRegression ────────────────────────────────────────────────────────

def train_logistic(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    C: float = 1.0,
) -> Pipeline:
    """Train a balanced logistic regression with StandardScaler."""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                class_weight="balanced",
                C=C,
                max_iter=1_000,
                random_state=42,
                solver="lbfgs",
            ),
        ),
    ])
    pipe.fit(X_train, y_train)
    return pipe


# ── LightGBM ──────────────────────────────────────────────────────────────────

def train_lgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> "lgb.LGBMClassifier":
    if not HAS_LGBM:
        raise RuntimeError("lightgbm is not installed in this environment")

    n_pos    = int(y_train.sum())
    n_neg    = len(y_train) - n_pos
    spw      = n_neg / max(n_pos, 1)

    clf = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        random_state=42,
        verbose=-1,
    )
    clf.fit(X_train, y_train)
    return clf


# ── score helper ──────────────────────────────────────────────────────────────

def get_scores(model: Classifier, X: pd.DataFrame) -> np.ndarray:
    """Return probability of the positive class (index 1) for each row."""
    return model.predict_proba(X)[:, 1]
