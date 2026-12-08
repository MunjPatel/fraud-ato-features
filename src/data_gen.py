"""
Synthetic login + payment event generator for ATO (account-takeover) feature lab.

Design:
- 2 000 users, each producing ~30 login/payment events over 180 days
- Each user has 2–3 "habitual" IPs and 1–2 "habitual" devices from a home region
- Benign events: habitual IP/device, home-region geo, log-normal amount, low clock skew
- ATO events (~3 %): novel device, foreign-region IP/geo, 3–8× normal amount, high clock skew

The generated DataFrame has these raw columns:
  user_id, event_id, timestamp, device_id, ip_address,
  lat, lon, amount, device_clock_skew_sec, is_ato,
  _habitual_ip_ground_truth   (reference only — not used as a model feature)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List

import numpy as np
import pandas as pd

# ── constants ────────────────────────────────────────────────────────────────
SEED: int = 42
N_USERS: int = 2_000
EVENTS_PER_USER: int = 30
ATO_RATE: float = 0.030          # 3 % of events are ATO

# Regions 0-4 → "home" regions;  5-9 → "foreign" (attacker proxies)
REGION_COORDS: dict[int, tuple[float, float]] = {
    0: (40.71, -74.00),   # New York
    1: (34.05, -118.24),  # Los Angeles
    2: (51.51,  -0.13),   # London
    3: (48.86,   2.35),   # Paris
    4: (35.68, 139.69),   # Tokyo
    5: (55.75,  37.62),   # Moscow
    6: (19.43, -99.13),   # Mexico City
    7: (28.61,  77.21),   # Delhi
    8: (-23.55, -46.63),  # São Paulo
    9: ( 1.35, 103.82),   # Singapore
}


# ── helpers ───────────────────────────────────────────────────────────────────

def _ip(region: int, rng: np.random.Generator) -> str:
    """Fake IP address encoding the geographic region."""
    r = int(rng.integers(1, 254))
    s = int(rng.integers(1, 254))
    return f"10.{region}.{r}.{s}"


def _device_id(user_id: int, slot: int) -> str:
    h = hashlib.md5(f"{user_id}-{slot}".encode()).hexdigest()[:8]
    return f"dev-{h}"


# ── user profiles ─────────────────────────────────────────────────────────────

@dataclass
class UserProfile:
    user_id: int
    home_region: int
    home_lat: float
    home_lon: float
    habitual_ips: List[str]
    habitual_devices: List[str]
    typical_amount_mean: float


def generate_user_profiles(rng: np.random.Generator) -> List[UserProfile]:
    profiles: List[UserProfile] = []
    for uid in range(N_USERS):
        region = int(rng.integers(0, 5))
        base_lat, base_lon = REGION_COORDS[region]
        lat = float(base_lat + rng.normal(0, 0.5))
        lon = float(base_lon + rng.normal(0, 0.5))

        n_ips = int(rng.integers(2, 4))
        ips = [_ip(region, rng) for _ in range(n_ips)]

        n_devices = int(rng.integers(1, 3))
        devices = [_device_id(uid, i) for i in range(n_devices)]

        mean_amount = float(rng.uniform(20, 200))
        profiles.append(UserProfile(
            user_id=uid,
            home_region=region,
            home_lat=lat,
            home_lon=lon,
            habitual_ips=ips,
            habitual_devices=devices,
            typical_amount_mean=mean_amount,
        ))
    return profiles


# ── event generation ──────────────────────────────────────────────────────────

def generate_events(
    profiles: List[UserProfile],
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows = []
    base_time = datetime(2026, 1, 1)

    for profile in profiles:
        t = base_time + timedelta(days=int(rng.integers(0, 30)))

        for event_idx in range(EVENTS_PER_USER):
            is_ato = bool(rng.random() < ATO_RATE)
            # advance time by an exponentially distributed gap
            t += timedelta(hours=float(rng.exponential(scale=12.0)))

            if is_ato:
                ato_region = int(rng.integers(5, 10))
                blat, blon = REGION_COORDS[ato_region]
                lat = float(blat + rng.normal(0, 0.5))
                lon = float(blon + rng.normal(0, 0.5))
                ip = _ip(ato_region, rng)
                device_id = _device_id(profile.user_id, int(rng.integers(10, 100)))
                # Attackers try to stay below obvious thresholds (~Benford-aware fraud)
                amount = float(rng.uniform(1.3, 2.5)) * profile.typical_amount_mean
                clock_skew = float(rng.normal(0, 30))   # high skew
                habitual_ip_flag = False
            else:
                lat = float(profile.home_lat + rng.normal(0, 0.10))
                lon = float(profile.home_lon + rng.normal(0, 0.10))
                ip = str(rng.choice(profile.habitual_ips))
                device_id = str(rng.choice(profile.habitual_devices))
                raw = float(rng.lognormal(
                    np.log(max(1.0, profile.typical_amount_mean)), 0.3
                ))
                amount = max(1.0, raw)
                clock_skew = float(rng.normal(0, 2))    # low skew
                habitual_ip_flag = True

            rows.append({
                "user_id": profile.user_id,
                "event_id": f"evt-{profile.user_id}-{event_idx}",
                "timestamp": t,
                "device_id": device_id,
                "ip_address": ip,
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "amount": round(amount, 2),
                "device_clock_skew_sec": round(clock_skew, 3),
                "is_ato": int(is_ato),
                "_habitual_ip_ground_truth": int(habitual_ip_flag),
            })

    df = pd.DataFrame(rows)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


# ── public entry point ────────────────────────────────────────────────────────

def generate_dataset(seed: int = SEED) -> pd.DataFrame:
    """Return the full synthetic event log as a DataFrame."""
    rng = np.random.default_rng(seed)
    profiles = generate_user_profiles(rng)
    return generate_events(profiles, rng)
