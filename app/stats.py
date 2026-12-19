"""Small, dependency-light statistics for the explanatory pages.

Everything here works on counts or on the saved per-row predictions in
artifacts/, so the pages can show honest uncertainty next to each headline.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n (95% by default)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if k <= 0 else max(0.0, mid - half)
    hi = 1.0 if k >= n else min(1.0, mid + half)
    return (lo, hi)


def ratio_ci(k1: int, n1: int, k2: int, n2: int,
             z: float = Z95) -> tuple[float, float, float]:
    """Ratio of two proportions (k1/n1) / (k2/n2) with a Katz log interval.

    Returns (ratio, lo, hi); NaN when either count is zero.
    """
    if min(k1, k2, n1, n2) <= 0:
        return (float("nan"),) * 3
    r = (k1 / n1) / (k2 / n2)
    se = math.sqrt(1 / k1 - 1 / n1 + 1 / k2 - 1 / n2)
    return (r, r * math.exp(-z * se), r * math.exp(z * se))


def precision_at(prevalence: float, detection: float, false_alarm: float) -> float:
    """Share of alerts that are real if `prevalence` of points were degraded."""
    tp = prevalence * detection
    fp = (1 - prevalence) * false_alarm
    return tp / (tp + fp) if tp + fp > 0 else float("nan")


def rule_of_three(n: int) -> float:
    """Approximate 95% upper bound on a rate when 0 events were seen in n trials."""
    return 3.0 / n if n > 0 else float("nan")


def rising_edges(flags) -> np.ndarray:
    """True where an alert starts (False -> True)."""
    f = np.asarray(flags, dtype=bool)
    return f & ~np.r_[False, f[:-1]]


# ---------------------------------------------------------------------------
# Marine helpers on the saved artifacts
# ---------------------------------------------------------------------------

def marine_headline(mm: dict, target: str = "kMc") -> dict:
    """Counts and 95% intervals behind the marine headline numbers."""
    s = mm["targets"][target]["test"]
    n_h, n_test = int(s["n_healthy"]), int(mm["n"]["test"])
    k_ua = int(round(s["ua_false_alarm_rate"] * n_h))
    k_nv = int(round(s["naive_false_alarm_rate"] * n_h))
    k_cov = int(round(s["coverage_adaptive"] * n_test))
    ratio, r_lo, r_hi = ratio_ci(k_nv, n_h, k_ua, n_h)
    return {
        "n_healthy": n_h, "n_test": n_test,
        "ua_k": k_ua, "ua_rate": k_ua / n_h, "ua_ci": wilson(k_ua, n_h),
        "naive_k": k_nv, "naive_rate": k_nv / n_h, "naive_ci": wilson(k_nv, n_h),
        "ratio": ratio, "ratio_ci": (r_lo, r_hi),
        "cov_k": k_cov, "coverage": k_cov / n_test, "cov_ci": wilson(k_cov, n_test),
        "target_coverage": 1 - float(mm["alpha"]),
    }


def matched_comparison(test: pd.DataFrame, target: str, thr: float) -> dict:
    """Confirmed rule vs a conventional alarm whose threshold is moved down
    until it makes exactly as many false alarms on healthy test points.

    The moved threshold is picked on the test set itself, so it is a
    best-case (hindsight) setting for the conventional alarm.
    """
    y = test[target].to_numpy()
    mu = test[f"{target}_mu"].to_numpy()
    hi = test[f"{target}_hi"].to_numpy()
    bad = y < thr
    conf = hi < thr
    naive = mu < thr
    n_fa = int((conf & ~bad).sum())
    healthy_mu = np.sort(mu[~bad])
    cut = healthy_mu[n_fa] if n_fa < len(healthy_mu) else np.inf
    moved = mu < cut
    out = {"shift": float(thr - cut), "n_false": n_fa}
    for name, flag in (("conventional", naive), ("moved", moved), ("confirmed", conf)):
        out[name] = {"false_alarm": float(flag[~bad].mean()),
                     "detection": float(flag[bad].mean())}
    return out


def alert_burden(voyage: pd.DataFrame, target: str, thr: float) -> dict:
    """Alerts started while healthy on the replay voyage, per 1,000 healthy hours.

    Uses the debounced alert states the console shows (raised after 3 flagged
    hours in a row) and, for comparison, the raw hourly flags.
    """
    healthy = voyage[target].to_numpy() >= thr
    hours = int(healthy.sum())
    raw = {
        "conventional": voyage[f"{target}_naive"],
        "watch": voyage[f"{target}_watch"].astype(bool) | voyage[f"{target}_confirmed"].astype(bool),
        "confirmed": voyage[f"{target}_confirmed"],
    }
    shown = {
        "conventional": voyage[f"{target}_naive_state"],
        "watch": voyage[f"{target}_watch_state"],
        "confirmed": voyage[f"{target}_confirmed_state"],
    }
    out = {"healthy_hours": hours, "upper_if_zero": rule_of_three(hours) * 1000}
    for k in raw:
        n_raw = int((rising_edges(raw[k]) & healthy).sum())
        n_shown = int((rising_edges(shown[k]) & healthy).sum())
        out[k] = {"n": n_shown, "per_1000": 1000 * n_shown / hours if hours else float("nan"),
                  "n_raw": n_raw, "raw_per_1000": 1000 * n_raw / hours if hours else float("nan")}
    return out


def wash_hour(voyage: pd.DataFrame) -> int | None:
    """Hour of the compressor wash in the replay voyage, if any."""
    if "wash" not in voyage:
        return None
    hits = np.flatnonzero(voyage["wash"].astype(bool).to_numpy())
    return int(voyage["step"].iloc[hits[0]]) if len(hits) else None


# ---------------------------------------------------------------------------
# Energy helpers (read defensively: the metrics file may gain or rename keys)
# ---------------------------------------------------------------------------

def _first(d: dict, keys: tuple[str, ...], contains: str | None = None):
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return d[k]
    if contains and isinstance(d, dict):
        for k, v in d.items():
            if contains in k and isinstance(v, (int, float)):
                return v
    return None


def energy_coverage_steps(em: dict) -> dict:
    """Uncalibrated -> static conformal -> drift-adaptive coverage, or None each."""
    if not isinstance(em, dict):
        em = {}
    steps = em.get("coverage_steps")
    if isinstance(steps, list):
        got = {r.get("step"): r.get("coverage") for r in steps if isinstance(r, dict)}
        if got.get("adaptive") is not None:
            return {k: got.get(k) for k in ("raw", "static", "adaptive")}
    cov = em.get("coverage", {})
    return {
        "raw": _first(cov, ("raw_quantile_regression", "raw")),
        "static": _first(cov, ("cqr_static", "static")),
        "adaptive": _first(cov, ("cqr_aci", "aci", "cqr_aci_asym", "aci_asym",
                                 "drift_adaptive"), contains="aci"),
    }
