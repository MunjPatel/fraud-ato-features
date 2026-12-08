#!/usr/bin/env python
"""
ATO Feature Lab — MVP runner.

Steps
-----
1. Generate (or load cached) synthetic event dataset
2. Engineer ATO features (ip_habitualness, geo_velocity, etc.)
3. Time-aware 80/20 train-test split
4. Train baseline (amount-only LR) + ATO LR + ATO LightGBM
5. Evaluate: PR-AUC, Precision@k (k=50,100,200,500,1000), Lift
6. Save metrics.json + interactive Plotly HTML charts to outputs/

Usage
-----
    python scripts/run_mvp.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# ── path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]      # 04_fraud_ato_features/
SHARED_ROOT  = PROJECT_ROOT.parent.parent               # repo root/

sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(SHARED_ROOT))

# ── imports ───────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from data_gen   import generate_dataset
from evaluation import (
    compute_lift,
    evaluate_model,
    get_pr_curve,
    precision_at_k,
    serialisable,
)
from features   import ATO_FEATURES, BASELINE_FEATURES, add_ato_features
from models     import HAS_LGBM, get_scores, train_lgbm, train_logistic

try:
    from shared.plot_theme import COLORS, apply_plotly_theme
    HAS_THEME = True
except ImportError:
    HAS_THEME = False
    COLORS = {
        "bg": "#0f1419", "panel": "#1a2332", "text": "#e7ecf3",
        "muted": "#8b9bb4", "accent": "#2dd4bf", "accent2": "#38bdf8",
        "warn": "#f59e0b", "danger": "#f87171", "good": "#34d399",
        "grid": "#243044",
    }

OUT        = PROJECT_ROOT / "outputs"
DATA_CACHE = PROJECT_ROOT / "data" / "cache"
OUT.mkdir(exist_ok=True)
DATA_CACHE.mkdir(parents=True, exist_ok=True)

PALETTE = [COLORS["muted"], COLORS["accent2"], COLORS["accent"]]


# ── helpers ───────────────────────────────────────────────────────────────────

def _theme(fig: go.Figure) -> go.Figure:
    if HAS_THEME:
        apply_plotly_theme(fig)
    return fig


def _write_html(fig: go.Figure, name: str) -> Path:
    path = OUT / name
    pio.write_html(fig, str(path))
    print(f"   ↳ {path}")
    return path


# ── plots ─────────────────────────────────────────────────────────────────────

def plot_pr_curves(results: list, y_test: np.ndarray) -> None:
    fig = go.Figure()
    dash_map = ["dash", "dot", "solid"]

    for i, r in enumerate(results):
        prec, rec, _ = get_pr_curve(r["_y_true"], r["_scores"])
        fig.add_trace(go.Scatter(
            x=rec, y=prec, mode="lines",
            name=f"{r['name']}  PR-AUC={r['pr_auc']:.4f}",
            line=dict(color=PALETTE[i % len(PALETTE)], width=2.5,
                      dash=dash_map[i % len(dash_map)]),
        ))

    ato_rate = float(y_test.mean())
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[ato_rate, ato_rate], mode="lines",
        name=f"Random ({ato_rate:.3f})",
        line=dict(color=COLORS["warn"], width=1.5, dash="longdash"),
    ))
    fig.update_layout(
        title="Precision-Recall Curve — ATO Detection",
        xaxis_title="Recall", yaxis_title="Precision",
        xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
        legend=dict(x=0.55, y=0.95),
    )
    _write_html(_theme(fig), "pr_curves.html")


def plot_precision_at_k(results: list, y_test: np.ndarray) -> None:
    k_vals = [50, 100, 200, 500, 1_000, 2_000]
    fig = go.Figure()

    for i, r in enumerate(results):
        p_at_k = [precision_at_k(r["_y_true"], r["_scores"], k) for k in k_vals]
        fig.add_trace(go.Scatter(
            x=k_vals, y=p_at_k, mode="lines+markers",
            name=r["name"],
            line=dict(color=PALETTE[i % len(PALETTE)], width=2),
            marker=dict(size=6),
        ))

    ato_rate = float(y_test.mean())
    fig.add_trace(go.Scatter(
        x=k_vals, y=[ato_rate] * len(k_vals), mode="lines",
        name="Random baseline",
        line=dict(color=COLORS["warn"], width=1.5, dash="dash"),
    ))
    fig.update_layout(
        title="Precision@k — ATO Detection",
        xaxis_title="k  (top-k scored events reviewed)",
        yaxis_title="Precision@k  (fraction that are real ATO)",
    )
    _write_html(_theme(fig), "precision_at_k.html")


def plot_feature_importance(lgbm_model) -> None:  # type: ignore[type-arg]
    importance = lgbm_model.feature_importances_
    names      = ATO_FEATURES
    idx        = np.argsort(importance)

    fig = go.Figure(go.Bar(
        x=[importance[i] for i in idx],
        y=[names[i]      for i in idx],
        orientation="h",
        marker_color=COLORS["accent"],
    ))
    fig.update_layout(
        title="LightGBM Feature Importance",
        xaxis_title="Gain", yaxis_title="Feature",
    )
    _write_html(_theme(fig), "feature_importance.html")


def plot_score_distributions(df_test: pd.DataFrame, scores: np.ndarray) -> None:
    """Overlay score histograms for ATO vs benign events."""
    mask_ato    = df_test["is_ato"].values == 1
    mask_benign = ~mask_ato

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=scores[mask_benign], name="Benign",
        nbinsx=60, opacity=0.7,
        marker_color=COLORS["muted"],
        histnorm="probability density",
    ))
    fig.add_trace(go.Histogram(
        x=scores[mask_ato], name="ATO",
        nbinsx=60, opacity=0.85,
        marker_color=COLORS["danger"],
        histnorm="probability density",
    ))
    fig.update_layout(
        title="Model Score Distributions — ATO vs Benign",
        xaxis_title="Predicted ATO probability",
        yaxis_title="Density",
        barmode="overlay",
    )
    _write_html(_theme(fig), "score_distributions.html")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> dict:
    print("=" * 62)
    print("  ATO Feature Lab — MVP Run")
    print("=" * 62)

    # 1. Data ──────────────────────────────────────────────────────────────────
    cache_raw  = DATA_CACHE / "events_raw.parquet"
    cache_feat = DATA_CACHE / "events_features.parquet"

    if cache_raw.exists():
        print("[1/5] Loading cached raw dataset …")
        df_raw = pd.read_parquet(cache_raw)
    else:
        print("[1/5] Generating synthetic dataset …")
        df_raw = generate_dataset(seed=42)
        df_raw.to_parquet(cache_raw, index=False)

    n_total = len(df_raw)
    n_ato   = int(df_raw["is_ato"].sum())
    print(f"      {n_total:,} events  |  {n_ato:,} ATO  ({n_ato/n_total*100:.1f} %)")

    # 2. Feature engineering ───────────────────────────────────────────────────
    if cache_feat.exists():
        print("[2/5] Loading cached feature dataset …")
        df = pd.read_parquet(cache_feat)
    else:
        print("[2/5] Engineering ATO features …")
        df = add_ato_features(df_raw)
        df.to_parquet(cache_feat, index=False)

    # 3. Time-aware split ──────────────────────────────────────────────────────
    print("[3/5] Time-aware 80/20 split …")
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(df_sorted) * 0.80)
    df_train  = df_sorted.iloc[:split_idx].copy()
    df_test   = df_sorted.iloc[split_idx:].copy()

    n_test_ato = int(df_test["is_ato"].sum())
    print(f"      Train {len(df_train):,}  |  Test {len(df_test):,}  "
          f"({n_test_ato} ATO in test, {n_test_ato/len(df_test)*100:.2f} %)")

    X_tr_base  = df_train[BASELINE_FEATURES].fillna(0.0)
    X_te_base  = df_test[BASELINE_FEATURES].fillna(0.0)
    X_tr_all   = df_train[ATO_FEATURES].fillna(0.0)
    X_te_all   = df_test[ATO_FEATURES].fillna(0.0)
    y_train    = df_train["is_ato"].values
    y_test     = df_test["is_ato"].values

    # 4. Training ──────────────────────────────────────────────────────────────
    print("[4/5] Training models …")

    base_model   = train_logistic(X_tr_base, y_train)
    base_scores  = get_scores(base_model, X_te_base)
    base_result  = evaluate_model(y_test, base_scores, "Baseline (amount only)")
    print(f"      Baseline LR         PR-AUC = {base_result['pr_auc']:.4f}")

    atolr_model  = train_logistic(X_tr_all, y_train)
    atolr_scores = get_scores(atolr_model, X_te_all)
    atolr_result = evaluate_model(y_test, atolr_scores, "ATO LogReg")
    print(f"      ATO LogReg          PR-AUC = {atolr_result['pr_auc']:.4f}")

    lgbm_result = None
    if HAS_LGBM:
        lgbm_model   = train_lgbm(X_tr_all, y_train)
        lgbm_scores  = get_scores(lgbm_model, X_te_all)
        lgbm_result  = evaluate_model(y_test, lgbm_scores, "ATO LightGBM")
        print(f"      ATO LightGBM        PR-AUC = {lgbm_result['pr_auc']:.4f}")

    # 5. Metrics & lift ────────────────────────────────────────────────────────
    print("[5/5] Computing lift and saving outputs …")

    best_ato_result = lgbm_result if lgbm_result is not None else atolr_result
    lift = compute_lift(best_ato_result, base_result)

    results = [base_result, atolr_result]
    if lgbm_result:
        results.append(lgbm_result)

    # Print summary table
    print()
    print(f"{'Model':<28} {'PR-AUC':>8} {'P@100':>8} {'P@500':>8}")
    print("─" * 56)
    for r in results:
        print(f"{r['name']:<28} {r['pr_auc']:>8.4f}"
              f" {r['precision@100']:>8.4f} {r['precision@500']:>8.4f}")
    print("─" * 56)
    print()
    print(f"🔺 Lift  ({best_ato_result['name']} vs Baseline)")
    print(f"   PR-AUC lift  :  {lift['pr_auc_lift']:.2f}×")
    print(f"   P@100  lift  :  {lift.get('precision@100_lift', 'n/a'):.2f}×")
    print(f"   P@500  lift  :  {lift.get('precision@500_lift', 'n/a'):.2f}×")
    print()

    # Save metrics.json
    metrics_out: dict = {
        "baseline": serialisable(base_result),
        "ato_lr":   serialisable(atolr_result),
        "lift":     lift,
        "n_test":   int(len(df_test)),
        "n_test_ato": int(n_test_ato),
        "ato_rate_test": float(n_test_ato / len(df_test)),
    }
    if lgbm_result:
        metrics_out["ato_lgbm"] = serialisable(lgbm_result)

    with open(OUT / "metrics.json", "w") as fh:
        json.dump(metrics_out, fh, indent=2)
    print(f"   ↳ {OUT / 'metrics.json'}")

    # Plots
    plot_pr_curves(results, y_test)
    plot_precision_at_k(results, y_test)
    if lgbm_result:
        plot_feature_importance(lgbm_model)
        plot_score_distributions(df_test, lgbm_scores)

    print(f"\n✅  MVP complete — outputs in {OUT}")
    return metrics_out


if __name__ == "__main__":
    main()
