"""
ATO Feature Lab — Streamlit dashboard.

Tabs
----
1. Overview      – lift summary cards + PR-AUC comparison
2. Precision@k   – interactive k-slider + precision/recall curves
3. Feature Dists – KDE-style histograms of each ATO feature
4. Score Inspect – per-event score explorer with threshold control

Usage
-----
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# ── path setup ────────────────────────────────────────────────────────────────
APP_DIR      = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
SHARED_ROOT  = PROJECT_ROOT.parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(SHARED_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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

from evaluation import (
    evaluate_model,
    get_pr_curve,
    precision_at_k,
    recall_at_k,
)
from features import ATO_FEATURES, BASELINE_FEATURES

OUT        = PROJECT_ROOT / "outputs"
DATA_CACHE = PROJECT_ROOT / "data" / "cache"

PALETTE = [COLORS["muted"], COLORS["accent2"], COLORS["accent"]]


# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ATO Feature Lab",
    page_icon="🔐",
    layout="wide",
)

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: {COLORS['bg']}; color: {COLORS['text']}; }}
    .metric-card {{
        background: {COLORS['panel']}; border-radius: 8px;
        padding: 16px 20px; text-align: center;
    }}
    .metric-label {{ color: {COLORS['muted']}; font-size: 0.85rem; }}
    .metric-value {{ color: {COLORS['accent']}; font-size: 2rem; font-weight: 700; }}
    .metric-delta {{ color: {COLORS['good']}; font-size: 0.9rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ── data loading ──────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading dataset …")
def load_features() -> pd.DataFrame | None:
    path = DATA_CACHE / "events_features.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return None


@st.cache_data(show_spinner="Loading metrics …")
def load_metrics() -> dict | None:
    path = OUT / "metrics.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data(show_spinner="Training models for dashboard …")
def compute_results(_df: pd.DataFrame):
    """Train and evaluate models on the cached feature data."""
    from models import HAS_LGBM, get_scores, train_lgbm, train_logistic

    df_sorted = _df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(df_sorted) * 0.80)
    df_train  = df_sorted.iloc[:split_idx]
    df_test   = df_sorted.iloc[split_idx:]

    X_tr_base  = df_train[BASELINE_FEATURES].fillna(0.0)
    X_te_base  = df_test[BASELINE_FEATURES].fillna(0.0)
    X_tr_all   = df_train[ATO_FEATURES].fillna(0.0)
    X_te_all   = df_test[ATO_FEATURES].fillna(0.0)
    y_train    = df_train["is_ato"].values
    y_test     = df_test["is_ato"].values

    base_model  = train_logistic(X_tr_base, y_train)
    base_scores = get_scores(base_model, X_te_base)
    base_result = evaluate_model(y_test, base_scores, "Baseline (amount only)")

    atolr_model  = train_logistic(X_tr_all, y_train)
    atolr_scores = get_scores(atolr_model, X_te_all)
    atolr_result = evaluate_model(y_test, atolr_scores, "ATO LogReg")

    lgbm_result = None
    lgbm_scores_arr = None
    if HAS_LGBM:
        lgbm_model   = train_lgbm(X_tr_all, y_train)
        lgbm_scores_arr  = get_scores(lgbm_model, X_te_all)
        lgbm_result  = evaluate_model(y_test, lgbm_scores_arr, "ATO LightGBM")
        feature_imp  = dict(zip(ATO_FEATURES, lgbm_model.feature_importances_.tolist()))
    else:
        feature_imp = {}

    return {
        "df_test": df_test,
        "y_test": y_test,
        "baseline": base_result,
        "ato_lr": atolr_result,
        "ato_lgbm": lgbm_result,
        "lgbm_scores": lgbm_scores_arr,
        "feature_imp": feature_imp,
    }


def _theme(fig: go.Figure) -> go.Figure:
    if HAS_THEME:
        apply_plotly_theme(fig)
    return fig


# ── sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.title("🔐 ATO Feature Lab")
st.sidebar.caption("Stripe Radar–style account-takeover feature engineering")
st.sidebar.markdown("---")

needs_run = not (DATA_CACHE / "events_features.parquet").exists()
if needs_run:
    st.sidebar.warning("Run `python scripts/run_mvp.py` first to generate data.")

page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Precision@k", "Feature Distributions", "Score Inspector"],
)
st.sidebar.markdown("---")
st.sidebar.caption(f"Data cache: `{DATA_CACHE}`")
st.sidebar.caption(f"Outputs: `{OUT}`")


# ── load data ─────────────────────────────────────────────────────────────────

df = load_features()

if df is None:
    st.error(
        "No feature data found. Run the MVP script first:\n\n"
        "```bash\npython scripts/run_mvp.py\n```"
    )
    st.stop()

results_data = compute_results(df)
metrics_json = load_metrics()

baseline   = results_data["baseline"]
atolr      = results_data["ato_lr"]
ato_lgbm   = results_data["ato_lgbm"]
best_ato   = ato_lgbm if ato_lgbm is not None else atolr
y_test     = results_data["y_test"]
df_test    = results_data["df_test"]
feat_imp   = results_data["feature_imp"]
lgbm_scores = results_data["lgbm_scores"]

results_list = [r for r in [baseline, atolr, ato_lgbm] if r is not None]


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Overview
# ═══════════════════════════════════════════════════════════════════════════════

if page == "Overview":
    st.title("ATO Feature Lab — Overview")
    st.caption(
        "Account-takeover detection: measuring lift of device/IP/geo/clock-skew "
        "features over an amount-only baseline."
    )

    # ── metric cards ──────────────────────────────────────────────────────────
    pr_lift = best_ato["pr_auc"] / max(baseline["pr_auc"], 1e-9)
    p100_lift = (
        best_ato["precision@100"] / max(baseline["precision@100"], 1e-9)
        if "precision@100" in baseline else None
    )
    n_ato_test = int(y_test.sum())

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Best ATO PR-AUC",   f"{best_ato['pr_auc']:.4f}")
    with col2:
        st.metric("Baseline PR-AUC",   f"{baseline['pr_auc']:.4f}")
    with col3:
        st.metric("PR-AUC Lift",       f"{pr_lift:.2f}×", delta=f"+{(pr_lift-1)*100:.0f}%")
    with col4:
        st.metric("ATO events (test)", str(n_ato_test),
                  delta=f"{y_test.mean()*100:.2f}% rate")

    st.markdown("---")

    # ── PR curves ──────────────────────────────────────────────────────────────
    st.subheader("Precision-Recall Curves")
    fig_pr = go.Figure()
    dash_map = ["dash", "dot", "solid"]
    for i, r in enumerate(results_list):
        prec, rec, _ = get_pr_curve(r["_y_true"], r["_scores"])
        fig_pr.add_trace(go.Scatter(
            x=rec, y=prec, mode="lines",
            name=f"{r['name']}  (AUC={r['pr_auc']:.4f})",
            line=dict(color=PALETTE[i % len(PALETTE)], width=2.5,
                      dash=dash_map[i % len(dash_map)]),
        ))
    ato_rate = float(y_test.mean())
    fig_pr.add_trace(go.Scatter(
        x=[0, 1], y=[ato_rate, ato_rate], mode="lines",
        name=f"Random ({ato_rate:.3f})",
        line=dict(color=COLORS["warn"], width=1.5, dash="longdash"),
    ))
    fig_pr.update_layout(
        title="Precision-Recall Curves",
        xaxis_title="Recall", yaxis_title="Precision",
        xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
        height=450,
    )
    st.plotly_chart(_theme(fig_pr), use_container_width=True)

    # ── feature importance ────────────────────────────────────────────────────
    if feat_imp:
        st.subheader("LightGBM Feature Importance")
        sorted_items = sorted(feat_imp.items(), key=lambda x: x[1])
        fig_fi = go.Figure(go.Bar(
            x=[v for _, v in sorted_items],
            y=[k for k, _ in sorted_items],
            orientation="h",
            marker_color=COLORS["accent"],
        ))
        fig_fi.update_layout(
            xaxis_title="Gain", yaxis_title="Feature", height=380,
        )
        st.plotly_chart(_theme(fig_fi), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Precision@k
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Precision@k":
    st.title("Precision@k Analysis")
    st.caption(
        "How many ATO events are in the top-k highest-scored predictions? "
        "This directly maps to analyst workload efficiency."
    )

    k_max = min(5_000, len(y_test))
    k_val = st.slider("Select k", min_value=10, max_value=k_max, value=200, step=10)

    # Live metrics at selected k
    col1, col2, col3 = st.columns(3)
    for col, r, label in zip(
        [col1, col2, col3],
        [baseline, atolr, best_ato],
        ["Baseline", "ATO LogReg", "Best ATO"],
    ):
        p_k = precision_at_k(r["_y_true"], r["_scores"], k_val)
        rc_k = recall_at_k(r["_y_true"], r["_scores"], k_val)
        with col:
            st.metric(f"{label} P@{k_val}", f"{p_k:.4f}")
            st.caption(f"Recall@{k_val} = {rc_k:.4f}")

    st.markdown("---")

    # Precision@k curves
    k_vals = list(range(10, min(k_max + 1, 5_001), 50))
    fig_pk = go.Figure()
    for i, r in enumerate(results_list):
        p_at_k = [precision_at_k(r["_y_true"], r["_scores"], k) for k in k_vals]
        fig_pk.add_trace(go.Scatter(
            x=k_vals, y=p_at_k, mode="lines",
            name=r["name"],
            line=dict(color=PALETTE[i % len(PALETTE)], width=2.5),
        ))

    fig_pk.add_trace(go.Scatter(
        x=k_vals, y=[ato_rate] * len(k_vals), mode="lines",
        name="Random",
        line=dict(color=COLORS["warn"], width=1.5, dash="dash"),
    ))
    fig_pk.add_vline(x=k_val, line_color=COLORS["muted"], line_dash="dot", opacity=0.6)
    fig_pk.update_layout(
        title="Precision@k vs k",
        xaxis_title="k (top-k events reviewed)",
        yaxis_title="Precision@k",
        height=450,
    )
    st.plotly_chart(_theme(fig_pk), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Feature Distributions
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Feature Distributions":
    st.title("Feature Distributions — ATO vs Benign")
    st.caption(
        "Each ATO feature should discriminate between ATO (red) and benign (teal) events."
    )

    feat = st.selectbox("Choose feature", options=ATO_FEATURES, index=1)
    n_bins = st.slider("Histogram bins", 20, 120, 60)

    mask_ato    = df_test["is_ato"] == 1
    mask_benign = ~mask_ato

    series_ato    = df_test.loc[mask_ato,    feat].dropna()
    series_benign = df_test.loc[mask_benign, feat].dropna()

    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(
        x=series_benign, name="Benign",
        nbinsx=n_bins, opacity=0.65,
        marker_color=COLORS["accent"],
        histnorm="probability density",
    ))
    fig_dist.add_trace(go.Histogram(
        x=series_ato, name="ATO",
        nbinsx=n_bins, opacity=0.85,
        marker_color=COLORS["danger"],
        histnorm="probability density",
    ))
    fig_dist.update_layout(
        barmode="overlay",
        title=f"Distribution of `{feat}`",
        xaxis_title=feat, yaxis_title="Density",
        height=430,
    )
    st.plotly_chart(_theme(fig_dist), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Benign stats**")
        st.dataframe(series_benign.describe().to_frame().T, use_container_width=True)
    with col2:
        st.markdown("**ATO stats**")
        st.dataframe(series_ato.describe().to_frame().T, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Score Inspector
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Score Inspector":
    st.title("Score Inspector")
    st.caption(
        "Adjust the decision threshold and see precision / recall / F1 trade-offs."
    )

    scores_to_use = lgbm_scores if lgbm_scores is not None else best_ato["_scores"]
    model_name    = "ATO LightGBM" if lgbm_scores is not None else best_ato["name"]

    # Score histogram
    fig_hist = go.Figure()
    mask_ato    = y_test == 1
    fig_hist.add_trace(go.Histogram(
        x=scores_to_use[~mask_ato], name="Benign",
        nbinsx=80, opacity=0.65,
        marker_color=COLORS["accent"], histnorm="probability density",
    ))
    fig_hist.add_trace(go.Histogram(
        x=scores_to_use[mask_ato], name="ATO",
        nbinsx=80, opacity=0.85,
        marker_color=COLORS["danger"], histnorm="probability density",
    ))
    fig_hist.update_layout(
        barmode="overlay",
        title=f"Score Distributions — {model_name}",
        xaxis_title="Predicted ATO probability", yaxis_title="Density",
        height=380,
    )
    st.plotly_chart(_theme(fig_hist), use_container_width=True)

    # Threshold slider
    threshold = st.slider(
        "Decision threshold", min_value=0.01, max_value=0.99, value=0.50, step=0.01
    )

    preds   = (scores_to_use >= threshold).astype(int)
    tp      = int(((preds == 1) & (y_test == 1)).sum())
    fp      = int(((preds == 1) & (y_test == 0)).sum())
    fn      = int(((preds == 0) & (y_test == 1)).sum())
    tn      = int(((preds == 0) & (y_test == 0)).sum())
    prec    = tp / max(tp + fp, 1)
    rec     = tp / max(tp + fn, 1)
    f1      = 2 * prec * rec / max(prec + rec, 1e-9)
    flagged = tp + fp

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Precision",    f"{prec:.4f}")
    col2.metric("Recall",       f"{rec:.4f}")
    col3.metric("F1",           f"{f1:.4f}")
    col4.metric("Flagged",      str(flagged))
    col5.metric("True ATO caught", f"{tp} / {int(y_test.sum())}")

    # Confusion matrix mini-table
    cm_df = pd.DataFrame(
        {"Predicted 0": [tn, fn], "Predicted 1": [fp, tp]},
        index=["Actual 0", "Actual 1"],
    )
    st.markdown("**Confusion matrix**")
    st.dataframe(cm_df, use_container_width=False)

    st.markdown("---")
    st.subheader("Top flagged events")
    top_n = st.slider("Show top-N flagged", 10, 200, 50)
    top_idx = np.argsort(scores_to_use)[::-1][:top_n]
    top_df  = df_test.iloc[top_idx][
        ["event_id", "user_id", "timestamp", "amount",
         "device_id", "ip_address", "is_ato"] + ATO_FEATURES
    ].copy()
    top_df.insert(0, "score", np.round(scores_to_use[top_idx], 4))
    st.dataframe(top_df.reset_index(drop=True), use_container_width=True)
