"""Conformal prediction utilities (all methods are from the published literature).

- Split conformal prediction: Vovk et al. (2005); Lei et al. (2018)
- Locally adaptive (normalised) split conformal: Papadopoulos et al. (2008); Lei et al. (2018)
- Conformalized quantile regression (CQR): Romano, Patterson & Candes (2019)
- Adaptive conformal inference (ACI) for time series: Gibbs & Candes (2021),
  here also with one-sided processes and delayed feedback (an outcome only
  enters the update once it would have been known in real time)
"""
from __future__ import annotations

import heapq
from collections import deque

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1 - alpha) quantile of calibration scores.

    Returns +inf when the calibration set is too small to certify the level.
    """
    scores = np.sort(np.asarray(scores, dtype=float))
    n = scores.size
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float("inf")
    return float(scores[max(k, 1) - 1])


def split_scores(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(y) - np.asarray(mu))


def normalized_scores(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(y) - np.asarray(mu)) / np.asarray(sigma)


def cqr_scores(y: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    return np.maximum(np.asarray(q_lo) - y, y - np.asarray(q_hi))


def interval_split(mu: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    return mu - q, mu + q


def interval_normalized(mu: np.ndarray, sigma: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    return mu - q * sigma, mu + q * sigma


def interval_cqr(q_lo: np.ndarray, q_hi: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    return q_lo - q, q_hi + q


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi)))


def aci_cqr(
    y: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    init_scores: np.ndarray,
    alpha: float,
    gamma: float = 0.005,
    window: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Online adaptive conformal inference on top of CQR scores.

    Symmetric ACI with immediate feedback: it assumes y_t is revealed before
    step t + 1 is forecast. The interval at step t uses the initial
    calibration scores plus the scores of rows 0 .. t-1, and the current
    miscoverage level alpha_t; then alpha_{t+1} = alpha_t + gamma * (alpha - err_t).
    For multi-step-ahead forecasts, whose outcomes arrive later, use
    `aci_cqr_delayed`, which only uses outcomes known at each step.

    `window` restricts the score pool to the most recent scores.
    Returns (lo, hi, alpha_t trajectory).
    """
    y, q_lo, q_hi = map(lambda a: np.asarray(a, dtype=float), (y, q_lo, q_hi))
    pool = list(np.asarray(init_scores, dtype=float))
    n = y.size
    lo, hi, alphas = np.empty(n), np.empty(n), np.empty(n)
    a_t = alpha
    max_score = float(np.max(pool))
    for t in range(n):
        alphas[t] = a_t
        recent = np.asarray(pool[-window:] if window else pool)
        if a_t >= 1:
            q = -np.inf
        elif a_t <= 0:
            q = np.inf
        else:
            q = conformal_quantile(recent, a_t)
        if not np.isfinite(q):
            # fall back to the widest / narrowest finite interval seen so far
            q = max_score * 1.5 if q > 0 else float(np.min(recent))
        lo[t], hi[t] = q_lo[t] - q, q_hi[t] + q
        err = 0.0 if lo[t] <= y[t] <= hi[t] else 1.0
        a_t = a_t + gamma * (alpha - err)
        s = max(q_lo[t] - y[t], y[t] - q_hi[t])
        pool.append(s)
        max_score = max(max_score, s)
    return lo, hi, alphas


def aci_one_sided(
    y: np.ndarray,
    bound: np.ndarray,
    side: str,
    init_scores: np.ndarray,
    alpha: float,
    gamma: float = 0.005,
    window: int | None = None,
    available_at: np.ndarray | None = None,
    init_available_at: np.ndarray | None = None,
    cap_to_pool: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided ACI with delayed feedback.

    `side="upper"` calibrates an upper bound  bound_t + q_t  (score y - bound);
    `side="lower"` calibrates a lower bound  bound_t - q_t  (score bound - y).
    Each targets a long-run miss rate of `alpha` on its own side.

    Row i's outcome (its score and whether it was missed) enters the score
    pool and the alpha update only from step `available_at[i]` on, which must
    be later than i (default i + 1: classic ACI). `init_available_at` does the
    same for the initial scores (default: all known before step 0). So the
    offset q_t at step t uses only outcomes that are known at step t.

    Edge cases: in Gibbs & Candes, alpha_t <= 0 (or a level the pool is too
    small to certify) gives an unbounded bound (q = +inf, never missed) and
    alpha_t >= 1 an empty one (q = -inf). With `cap_to_pool=True` (default)
    the bound is instead capped at the largest (or smallest) score in the
    pool, i.e. the widest interval the recent data support, and misses are
    counted against that capped bound, which is what an operator would see.
    With `cap_to_pool=False` q may hold +-inf. Returns (q_t, alpha_t).
    """
    if side not in ("upper", "lower"):
        raise ValueError("side must be 'upper' or 'lower'")
    y, bound = np.asarray(y, dtype=float), np.asarray(bound, dtype=float)
    n = y.size
    scores = (y - bound) if side == "upper" else (bound - y)
    avail = np.arange(1, n + 1) if available_at is None else np.asarray(available_at, dtype=int)
    if np.any(avail <= np.arange(n)):
        raise ValueError("available_at[i] must be > i: an outcome cannot be used at or before its own step")
    init = np.asarray(init_scores, dtype=float)
    init_avail = np.zeros(init.size, dtype=int) if init_available_at is None else np.asarray(init_available_at, dtype=int)

    pool: deque = deque(maxlen=window)
    pending: list = []  # heap of (available step, order, err or None, score)
    order = 0
    for s, a in zip(init, init_avail):
        if a <= 0:
            pool.append(float(s))
        else:
            heapq.heappush(pending, (int(a), order, None, float(s)))
            order += 1

    q_out, alphas = np.empty(n), np.empty(n)
    a_t = alpha
    for t in range(n):
        while pending and pending[0][0] <= t:
            _, _, err, s = heapq.heappop(pending)
            if err is not None:
                a_t += gamma * (alpha - err)
            pool.append(s)
        alphas[t] = a_t
        if a_t <= 0:
            q = np.inf
        elif a_t >= 1:
            q = -np.inf
        else:
            q = conformal_quantile(np.fromiter(pool, float, len(pool)), a_t)
        if cap_to_pool and not np.isfinite(q) and pool:
            q = max(pool) if q > 0 else min(pool)
        q_out[t] = q
        err = 1.0 if scores[t] > q else 0.0
        heapq.heappush(pending, (int(avail[t]), order, err, float(scores[t])))
        order += 1
    return q_out, alphas


def aci_cqr_delayed(
    y: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    init_y: np.ndarray,
    init_q_lo: np.ndarray,
    init_q_hi: np.ndarray,
    alpha: float,
    gamma: float = 0.005,
    window: int | None = None,
    available_at: np.ndarray | None = None,
    init_available_at: np.ndarray | None = None,
    cap_to_pool: bool = True,
) -> dict:
    """Two one-sided ACI processes around CQR bounds, each at alpha / 2.

    The lower and upper offsets adapt separately, so a forecast that is biased
    to one side widens only that side. Feedback is delayed as in
    `aci_one_sided`. Returns lo, hi (the 1 - alpha band; hi alone is a
    1 - alpha/2 one-sided upper bound), the offsets and both alpha_t paths.
    """
    kw = dict(gamma=gamma, window=window, available_at=available_at, init_available_at=init_available_at,
              cap_to_pool=cap_to_pool)
    q_l, a_l = aci_one_sided(y, q_lo, "lower", np.asarray(init_q_lo) - np.asarray(init_y), alpha / 2, **kw)
    q_u, a_u = aci_one_sided(y, q_hi, "upper", np.asarray(init_y) - np.asarray(init_q_hi), alpha / 2, **kw)
    return {"lo": np.asarray(q_lo, dtype=float) - q_l, "hi": np.asarray(q_hi, dtype=float) + q_u,
            "q_lo": q_l, "q_hi": q_u, "alpha_lo": a_l, "alpha_hi": a_u}
