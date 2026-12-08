"""Tests for evaluation module."""
import numpy as np
import pytest

from evaluation import (
    compute_lift,
    evaluate_model,
    pr_auc,
    precision_at_k,
    recall_at_k,
    serialisable,
)


# ── precision_at_k ─────────────────────────────────────────────────────────────

def test_precision_at_k_perfect():
    y     = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    assert precision_at_k(y, scores, k=3) == pytest.approx(1.0)


def test_precision_at_k_zero():
    y     = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.7])
    assert precision_at_k(y, scores, k=3) == pytest.approx(0.0)


def test_precision_at_k_partial():
    y     = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.5, 0.1])
    # top-2: indices 0, 1 → one positive → 0.5
    assert precision_at_k(y, scores, k=2) == pytest.approx(0.5)


def test_precision_at_k_larger_than_set():
    y     = np.array([1, 0, 1])
    scores = np.array([0.9, 0.5, 0.3])
    # k > len → clipped to len
    assert precision_at_k(y, scores, k=100) == pytest.approx(2 / 3)


def test_precision_at_k_zero_k():
    y     = np.array([1, 0])
    scores = np.array([0.9, 0.1])
    assert precision_at_k(y, scores, k=0) == pytest.approx(0.0)


# ── recall_at_k ───────────────────────────────────────────────────────────────

def test_recall_at_k_perfect():
    y     = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.3, 0.1])
    assert recall_at_k(y, scores, k=2) == pytest.approx(1.0)


def test_recall_at_k_partial():
    y     = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.3, 0.8, 0.1])
    # top-1: index 0 → 1 positive / 2 total → 0.5
    assert recall_at_k(y, scores, k=1) == pytest.approx(0.5)


def test_recall_at_k_no_positives():
    y     = np.array([0, 0, 0])
    scores = np.array([0.9, 0.5, 0.1])
    assert recall_at_k(y, scores, k=3) == pytest.approx(0.0)


# ── pr_auc ────────────────────────────────────────────────────────────────────

def test_pr_auc_perfect_classifier():
    y     = np.array([1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.3, 0.2, 0.1])
    assert pr_auc(y, scores) == pytest.approx(1.0, abs=1e-6)


def test_pr_auc_random_classifier():
    rng = np.random.default_rng(0)
    y     = rng.integers(0, 2, size=1_000)
    scores = rng.uniform(0, 1, size=1_000)
    # For random classifier PR-AUC ≈ prevalence; allow generous tolerance
    prevalence = y.mean()
    assert abs(pr_auc(y, scores) - prevalence) < 0.05


def test_pr_auc_in_unit_interval():
    rng = np.random.default_rng(7)
    y     = rng.integers(0, 2, size=200)
    scores = rng.uniform(0, 1, size=200)
    result = pr_auc(y, scores)
    assert 0.0 <= result <= 1.0


# ── evaluate_model ────────────────────────────────────────────────────────────

def test_evaluate_model_keys():
    y     = np.array([1, 0, 1, 0, 1])
    scores = np.array([0.9, 0.2, 0.8, 0.3, 0.7])
    result = evaluate_model(y, scores, "test_model", k_values=[2, 5])
    assert "name"           in result
    assert "pr_auc"         in result
    assert "precision@2"    in result
    assert "recall@2"       in result
    assert "_y_true"        in result
    assert "_scores"        in result


def test_evaluate_model_name():
    y     = np.array([1, 0])
    scores = np.array([0.9, 0.1])
    result = evaluate_model(y, scores, "my_model")
    assert result["name"] == "my_model"


# ── serialisable ──────────────────────────────────────────────────────────────

def test_serialisable_strips_private():
    d = {"name": "x", "pr_auc": 0.9, "_y_true": np.array([1, 0]), "_scores": np.array([0.9, 0.1])}
    s = serialisable(d)
    assert "_y_true"  not in s
    assert "_scores"  not in s
    assert "pr_auc"   in s


# ── compute_lift ──────────────────────────────────────────────────────────────

def test_compute_lift_above_one():
    """Better model should have lift > 1."""
    y = np.array([1] * 50 + [0] * 950)
    rng = np.random.default_rng(42)
    # 'good' scores: positives ranked higher
    scores_good = np.where(y == 1, rng.uniform(0.7, 1.0, 1000), rng.uniform(0.0, 0.5, 1000))
    scores_bad  = rng.uniform(0, 1, 1000)

    good   = evaluate_model(y, scores_good, "good",   k_values=[100])
    bad    = evaluate_model(y, scores_bad,  "random", k_values=[100])
    lift   = compute_lift(good, bad)

    assert lift["pr_auc_lift"] > 1.0


def test_compute_lift_equal_models():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.3, 0.8, 0.2])
    r1 = evaluate_model(y, scores, "m1", k_values=[2])
    r2 = evaluate_model(y, scores, "m2", k_values=[2])
    lift = compute_lift(r1, r2)
    assert lift["pr_auc_lift"] == pytest.approx(1.0, abs=1e-6)
