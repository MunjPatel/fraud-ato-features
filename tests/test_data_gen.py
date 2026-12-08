"""Tests for data_gen module."""
import numpy as np
import pandas as pd
import pytest

from data_gen import (
    ATO_RATE,
    EVENTS_PER_USER,
    N_USERS,
    generate_dataset,
    generate_user_profiles,
)


@pytest.fixture(scope="module")
def df():
    return generate_dataset(seed=0)


# ── shape & types ──────────────────────────────────────────────────────────────

def test_row_count(df):
    """Dataset should have N_USERS × EVENTS_PER_USER rows."""
    assert len(df) == N_USERS * EVENTS_PER_USER


def test_expected_columns(df):
    expected = {
        "user_id", "event_id", "timestamp", "device_id",
        "ip_address", "lat", "lon", "amount",
        "device_clock_skew_sec", "is_ato",
    }
    assert expected.issubset(set(df.columns))


def test_label_is_binary(df):
    assert set(df["is_ato"].unique()).issubset({0, 1})


# ── statistical properties ─────────────────────────────────────────────────────

def test_ato_rate_approx(df):
    """ATO rate should be within ±1.5 pp of the target rate."""
    observed = df["is_ato"].mean()
    assert abs(observed - ATO_RATE) < 0.015, f"ATO rate {observed:.3f} far from {ATO_RATE}"


def test_amounts_positive(df):
    assert (df["amount"] > 0).all()


def test_timestamps_monotone_per_user(df):
    """Events should be in chronological order within each user."""
    for uid, grp in df.groupby("user_id"):
        assert grp["timestamp"].is_monotonic_increasing, f"User {uid} timestamps not sorted"


def test_ato_amounts_higher(df):
    """ATO events should have higher average amounts than benign events.

    ATO attackers use 1.3–2.5× the user's typical amount, so the ATO mean
    should be clearly above the benign mean (which follows a log-normal
    distribution with lower average).
    """
    mu_ato    = df.loc[df["is_ato"] == 1, "amount"].mean()
    mu_benign = df.loc[df["is_ato"] == 0, "amount"].mean()
    assert mu_ato > mu_benign * 1.2, (
        f"Expected ATO amounts > 1.2× benign, got {mu_ato:.1f} vs {mu_benign:.1f}"
    )


def test_ato_clock_skew_higher(df):
    """ATO clock-skew std should be much higher than benign."""
    std_ato    = df.loc[df["is_ato"] == 1, "device_clock_skew_sec"].std()
    std_benign = df.loc[df["is_ato"] == 0, "device_clock_skew_sec"].std()
    assert std_ato > std_benign * 5, (
        f"Expected ATO skew std >> benign, got {std_ato:.2f} vs {std_benign:.2f}"
    )


# ── user profiles ──────────────────────────────────────────────────────────────

def test_user_profiles_count():
    rng = np.random.default_rng(1)
    profiles = generate_user_profiles(rng)
    assert len(profiles) == N_USERS


def test_user_profile_has_habitual_ips():
    rng = np.random.default_rng(2)
    profiles = generate_user_profiles(rng)
    for p in profiles[:20]:
        assert len(p.habitual_ips) >= 2
        assert len(p.habitual_devices) >= 1


def test_no_duplicate_event_ids(df):
    assert df["event_id"].nunique() == len(df)


def test_reproducibility():
    df1 = generate_dataset(seed=99)
    df2 = generate_dataset(seed=99)
    pd.testing.assert_frame_equal(df1, df2)
