"""Tests for features module."""
import math

import numpy as np
import pandas as pd
import pytest

from data_gen import generate_dataset
from features import (
    ATO_FEATURES,
    BASELINE_FEATURES,
    GEO_VEL_CAP_KMH,
    add_ato_features,
    haversine_km,
)


# ── haversine ──────────────────────────────────────────────────────────────────

def test_haversine_zero():
    assert haversine_km(40.0, -74.0, 40.0, -74.0) == pytest.approx(0.0, abs=1e-6)


def test_haversine_known_distance():
    # New York → London ≈ 5 570 km
    dist = haversine_km(40.71, -74.00, 51.51, -0.13)
    assert 5_400 < dist < 5_700, f"NYC→London distance unexpected: {dist:.0f} km"


def test_haversine_symmetry():
    d1 = haversine_km(0, 0, 10, 10)
    d2 = haversine_km(10, 10, 0, 0)
    assert d1 == pytest.approx(d2, rel=1e-6)


def test_haversine_non_negative():
    for _ in range(20):
        rng = np.random.default_rng(42)
        lat1, lon1 = rng.uniform(-90, 90), rng.uniform(-180, 180)
        lat2, lon2 = rng.uniform(-90, 90), rng.uniform(-180, 180)
        assert haversine_km(lat1, lon1, lat2, lon2) >= 0.0


# ── add_ato_features ───────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def df_feat():
    df_raw = generate_dataset(seed=42)
    return add_ato_features(df_raw)


def test_feature_columns_present(df_feat):
    for col in ATO_FEATURES:
        assert col in df_feat.columns, f"Missing column: {col}"


def test_ip_habitualness_in_unit_interval(df_feat):
    assert df_feat["ip_habitualness"].between(0.0, 1.0).all()


def test_geo_velocity_non_negative(df_feat):
    assert (df_feat["geo_velocity_kmh"] >= 0.0).all()


def test_geo_velocity_capped(df_feat):
    assert (df_feat["geo_velocity_kmh"] <= GEO_VEL_CAP_KMH + 1e-6).all()


def test_new_device_highval_binary(df_feat):
    assert set(df_feat["new_device_highval"].unique()).issubset({0, 1})


def test_device_seen_count_non_negative(df_feat):
    assert (df_feat["device_seen_count"] >= 0).all()


def test_first_event_has_zero_ip_habitualness(df_feat):
    """First event per user must have ip_habitualness == 0 (no history yet)."""
    first_events = df_feat.groupby("user_id").first().reset_index()
    assert (first_events["ip_habitualness"] == 0.0).all()


def test_first_event_has_zero_geo_velocity(df_feat):
    first_events = df_feat.groupby("user_id").first().reset_index()
    assert (first_events["geo_velocity_kmh"] == 0.0).all()


def test_no_leakage_ip_habitualness(df_feat):
    """ip_habitualness of a known-new IP should be 0 on its first appearance."""
    # For each user, the very first IP should have habitualness == 0
    for uid, grp in df_feat.groupby("user_id"):
        first_ip = grp.iloc[0]["ip_address"]
        first_hab = grp.iloc[0]["ip_habitualness"]
        assert first_hab == pytest.approx(0.0), (
            f"User {uid}: first event has non-zero ip_habitualness {first_hab}"
        )


def test_ato_has_lower_ip_habitualness(df_feat):
    """ATO events should have lower mean ip_habitualness than benign events."""
    mu_ato    = df_feat.loc[df_feat["is_ato"] == 1, "ip_habitualness"].mean()
    mu_benign = df_feat.loc[df_feat["is_ato"] == 0, "ip_habitualness"].mean()
    assert mu_ato < mu_benign, (
        f"ATO ip_habitualness ({mu_ato:.4f}) should be < benign ({mu_benign:.4f})"
    )


def test_ato_has_higher_geo_velocity(df_feat):
    """ATO events (foreign geo) should produce higher median geo_velocity."""
    # Use median to avoid influence of zero (first events)
    med_ato    = df_feat.loc[df_feat["is_ato"] == 1, "geo_velocity_kmh"].median()
    med_benign = df_feat.loc[df_feat["is_ato"] == 0, "geo_velocity_kmh"].median()
    assert med_ato > med_benign * 1.5, (
        f"ATO geo_vel median ({med_ato:.1f}) should be >> benign ({med_benign:.1f})"
    )


def test_feature_lists():
    assert "amount" in BASELINE_FEATURES
    assert len(BASELINE_FEATURES) == 1
    assert len(ATO_FEATURES) >= 5
    assert all(f in ATO_FEATURES for f in BASELINE_FEATURES)
