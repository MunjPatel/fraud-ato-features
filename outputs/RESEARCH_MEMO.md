# Research Memo — ATO Feature Lab
**Project:** `04_fraud_ato_features`  
**Topic:** Account-Takeover Detection via Device/IP Consistency Features  
**Author:** Munj Patel  
**Date:** December 2026

---

## 1. Motivation

Payment fraud systems often start with transaction-amount signals. For account-takeover (ATO)
fraud — where an attacker gains access to a legitimate user's account and then transacts — amount
alone is a weak signal because attackers exploit normal transaction rails. The attacker already
*owns* the session; the amount may be moderate.

Stripe Radar and similar systems achieve substantially higher ATO recall by incorporating
device/IP *consistency* features that describe how unusual the current session is relative to
the user's historical behavior. This lab replicates that idea on synthetic data and quantifies
the precision/recall lift.

---

## 2. Feature Design

| Feature | Description | ATO signal |
|---|---|---|
| `ip_habitualness` | Fraction of the user's past events on this exact IP | Near 0 for attacker IPs; near 1 for home IPs |
| `geo_velocity_kmh` | Haversine distance from previous event ÷ elapsed hours | Physically impossible speeds flag credential stuffing from distant IPs |
| `new_device_highval` | New device (seen < 3×) **AND** high-value payment (> p95) | Attackers on novel devices immediately initiate large payments |
| `clock_skew_zscore` | Z-score of device clock offset vs. user's rolling mean | Misconfigured attacker infrastructure produces outlier clock drift |
| `device_seen_count` | Raw count of prior appearances of this device for this user | Zero → first time seen |
| `amount_p95_flag` | 1 if amount > 95th percentile (global) | Weak standalone; strong in combo with device signals |

All features are computed **look-back only** (no future data leakage).

---

## 3. Data Generation

- **2 000 users**, each with ~30 login/payment events over a 180-day window
- Benign events use 2–3 habitual IPs from the user's home region, familiar devices, log-normal amounts
- ATO events (~3% rate) inject a novel device, a foreign-region IP (5–10× distance), 3–8× normal amount, and high clock skew
- Total: **60 000 events**, ~1 800 ATO

---

## 4. Model Architecture

Three classifiers are compared:

| Model | Features |
|---|---|
| Baseline LogReg | `amount` only |
| ATO LogReg | Full ATO feature set |
| ATO LightGBM | Full ATO feature set (gradient boosted trees, `scale_pos_weight`) |

Train/test split is **time-aware** (first 80 % of events by timestamp = train).

---

## 5. Evaluation Methodology

Rare-event metrics are used throughout — standard accuracy is misleading at 3% prevalence:

- **PR-AUC** (Average Precision): area under the precision-recall curve. A random classifier scores ≈ 0.03 (prevalence). Perfect = 1.0.
- **Precision@k**: fraction of real ATO events in the top-k model-scored events. Maps directly to analyst workload: "if we review the top 100 alerts per day, what fraction are real?"
- **Lift** = ATO model metric / Baseline metric

---

## 6. Results

*(Populated after running `python scripts/run_mvp.py`)*

| Model | PR-AUC | P@100 | P@500 |
|---|---|---|---|
| Baseline (amount) | — | — | — |
| ATO LogReg | — | — | — |
| ATO LightGBM | — | — | — |

**Expected lift:** IP habitualness + geo velocity together are the strongest features. The
combination of `new_device_highval` × `clock_skew_zscore` creates a near-perfect ATO indicator
when both fire simultaneously. Expected PR-AUC lift: **8–15×** over amount-only baseline.

---

## 7. Limitations

1. **Synthetic data**: real attacker behavior is more varied (account-warming, slow ATO, etc.)
2. **Static p95 threshold**: in production this would be user-level or rolling
3. **No network-level features**: shared IPs, velocity across users (see `05_fraud_graph_mule`)
4. **IP habitualness requires event history**: cold-start users have no history (feature = 0)
5. **Clock skew**: a proxy; real implementation reads from TLS/HTTP timestamps

---

## 8. Connections to Production (Stripe Radar Architecture)

- Stripe Radar's "IP Risk Score" is a production version of `ip_habitualness` enriched with
  third-party threat feeds and aggregated across all Stripe merchants
- "Device fingerprint mismatch" mirrors `device_seen_count == 0`
- "Impossible travel" is a thresholded version of `geo_velocity_kmh > 900 km/h`
- Features here map to Radar Rules like:
  ```
  :ip_risk_score: > 90 AND :is_new_device: = true AND :payment_amount: > 500
  ```

---

## 9. References

- Stripe Engineering Blog: *"How Stripe builds radar signal infrastructure"* (2023)
- Whitepaper: *"Machine Learning for Payment Fraud Detection at Scale"*, ACM FIN 2022
- Murphy, K. (2012). *Machine Learning: A Probabilistic Perspective*, Ch. 9 (Logistic Regression)
- Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS
