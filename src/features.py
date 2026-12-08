"""
ATO feature engineering — Stripe Radar style.

All features are computed with strict look-back (no leakage):
each row only sees events that occurred *before* it for the same user.

Features
--------
ip_habitualness      float  Fraction of prior events (same user) on this exact IP.
                            → low for attacker IPs; high for home IPs.

geo_velocity_kmh     float  Great-circle distance from previous event (km)
                            divided by elapsed hours.  Capped at 2 000 km/h.
                            → physically impossible velocities flag credential stuffing
                              from geographically distant IPs.

new_device_highval   int    1 if device seen < 3 times AND amount > global p95.
                            → classic ATO combo: attacker on new device immediately
                              initiates high-value payment.

clock_skew_zscore    float  Z-score of device_clock_skew_sec vs the user's own
                            rolling distribution (requires ≥3 prior events, else 0).
                            → misconfigured attacker clocks produce outlier skew.

device_seen_count    int    Raw count of prior appearances of this device for this user.
amount_p95_flag      int    1 if amount > 95th percentile of *all* amounts in the dataset.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import pandas as pd


# ── haversine ─────────────────────────────────────────────────────────────────

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in kilometres between two (lat, lon) points."""
    R = 6_371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return R * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


# ── main feature function ──────────────────────────────────────────────────────

GEO_VEL_CAP_KMH: float = 2_000.0  # commercial aircraft top speed ≈ 900; 2k = obvious flag


def add_ato_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ATO features to *df* (must contain the raw columns from data_gen).

    Returns a new DataFrame sorted by (user_id, timestamp) with six new columns.
    The original row order is NOT preserved — the caller should sort by timestamp
    for train/test splitting.
    """
    df = df.copy().sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    # Global amount threshold (computed on the full dataset — OK because it is a
    # rank-based threshold that does not use the label)
    amount_p95: float = float(df["amount"].quantile(0.95))

    n = len(df)
    ip_habitualness    = np.zeros(n, dtype=np.float64)
    geo_velocity_kmh   = np.zeros(n, dtype=np.float64)
    new_device_highval = np.zeros(n, dtype=np.int8)
    clock_skew_zscore  = np.zeros(n, dtype=np.float64)
    device_seen_count  = np.zeros(n, dtype=np.int32)

    for _uid, grp in df.groupby("user_id", sort=False):
        idx: List[int]   = grp.index.tolist()
        ips              = grp["ip_address"].tolist()
        lats             = grp["lat"].tolist()
        lons             = grp["lon"].tolist()
        times            = grp["timestamp"].tolist()
        devices          = grp["device_id"].tolist()
        amounts          = grp["amount"].tolist()
        skews            = grp["device_clock_skew_sec"].tolist()

        ip_history:    List[str]        = []
        device_counts: Dict[str, int]   = {}
        skew_history:  List[float]      = []

        for i, row_idx in enumerate(idx):
            # ── ip_habitualness ──────────────────────────────────────────────
            if ip_history:
                ip_habitualness[row_idx] = sum(1 for ip in ip_history if ip == ips[i]) / len(ip_history)
            # else stays 0.0

            # ── geo_velocity_kmh ─────────────────────────────────────────────
            if i > 0:
                dist = haversine_km(lats[i - 1], lons[i - 1], lats[i], lons[i])
                dt_hr = (times[i] - times[i - 1]).total_seconds() / 3_600.0
                if dt_hr > 0.0:
                    geo_velocity_kmh[row_idx] = min(dist / dt_hr, GEO_VEL_CAP_KMH)
            # else stays 0.0

            # ── device_seen_count & new_device_highval ────────────────────────
            seen = device_counts.get(devices[i], 0)
            device_seen_count[row_idx] = seen
            new_device_highval[row_idx] = int(seen < 3) * int(amounts[i] > amount_p95)

            # ── clock_skew_zscore ────────────────────────────────────────────
            if len(skew_history) >= 3:
                mu    = float(np.mean(skew_history))
                sigma = float(np.std(skew_history, ddof=1))
                if sigma > 0.0:
                    clock_skew_zscore[row_idx] = (skews[i] - mu) / sigma
            # else stays 0.0

            # update rolling histories
            ip_history.append(ips[i])
            device_counts[devices[i]] = seen + 1
            skew_history.append(skews[i])

    df["ip_habitualness"]    = ip_habitualness
    df["geo_velocity_kmh"]   = geo_velocity_kmh
    df["new_device_highval"] = new_device_highval.astype(int)
    df["clock_skew_zscore"]  = clock_skew_zscore
    df["device_seen_count"]  = device_seen_count.astype(int)
    df["amount_p95_flag"]    = (df["amount"] > amount_p95).astype(int)

    return df


# ── feature lists (used by models & scripts) ──────────────────────────────────

BASELINE_FEATURES: List[str] = ["amount"]

ATO_FEATURES: List[str] = [
    "amount",
    "ip_habitualness",
    "geo_velocity_kmh",
    "new_device_highval",
    "clock_skew_zscore",
    "device_seen_count",
    "amount_p95_flag",
]
