"""Tests for the conformal machinery (uses the lead's settled conformal.py)."""
import numpy as np

import pytest

from uaagent.conformal import aci_cqr, aci_cqr_delayed, aci_one_sided, conformal_quantile
from uaagent.marine import episodes


def test_conformal_quantile_finite_sample_index():
    scores = np.arange(1, 20, dtype=float)
    # (n+1)(1-alpha) = 20*0.9 = 18 -> 18th smallest score
    assert conformal_quantile(scores, 0.1) == 18.0
    # (n+1)(1-alpha) = 20*0.95 = 19 -> 19th smallest
    assert conformal_quantile(scores, 0.05) == 19.0
    # n=9, alpha=0.05: ceil(10*0.95)=10 > 9 -> cannot certify -> +inf
    assert np.isinf(conformal_quantile(np.arange(1, 10, dtype=float), 0.05))


def test_split_conformal_coverage_synthetic():
    rng = np.random.default_rng(0)
    cal_scores = np.abs(rng.normal(0.0, 1.0, 2000))
    mu_test = np.zeros(5000)
    y_test = rng.normal(0.0, 1.0, 5000)
    q = conformal_quantile(cal_scores, 0.1)
    cov = float(np.mean(np.abs(y_test - mu_test) <= q))
    assert cov >= 0.88
    assert cov <= 0.95  # sanity: not absurdly conservative


def test_aci_tracks_doubling_noise():
    rng = np.random.default_rng(1)
    y = np.r_[rng.normal(0.0, 1.0, 3000), rng.normal(0.0, 2.0, 3000)]
    init_scores = np.abs(rng.normal(0.0, 1.0, 1000))
    q_lo = np.zeros(y.size)
    q_hi = np.zeros(y.size)
    lo, hi, _ = aci_cqr(y, q_lo, q_hi, init_scores, alpha=0.1, window=1000)
    cov_aci = float(np.mean((y >= lo) & (y <= hi)))
    assert abs(cov_aci - 0.9) <= 0.02
    # static CQR cannot adapt: falls well below target after the shift
    q_static = conformal_quantile(init_scores, 0.1)
    cov_static = float(np.mean(np.abs(y) <= q_static))
    assert cov_static < 0.85


def test_episodes_debounce():
    flag = np.array([0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0], dtype=bool)
    state = episodes(flag, persist=3)
    assert state[2] == False and state[4] == True   # raises on 3rd True
    assert state[6] == True and state[8] == False   # clears on 3rd False
    assert not state[9:] .any()                     # single blip never raises
    from uaagent.marine import count_raises
    assert count_raises(state) == [4]


def test_one_sided_delayed_aci_holds_each_side_under_bias_drift():
    """Two one-sided processes at alpha/2 each balance the misses even when
    the forecast becomes biased, and feedback arrives 5 steps late."""
    rng = np.random.default_rng(3)
    n = 8000
    bias = np.r_[np.zeros(n // 2), np.full(n - n // 2, -1.0)]  # forecast too high later
    y = rng.normal(0.0, 1.0, n) + bias
    q_lo, q_hi = np.full(n, -1.645), np.full(n, 1.645)
    cal_y = rng.normal(0.0, 1.0, 2000)
    avail = np.arange(n) + 5
    r = aci_cqr_delayed(y, q_lo, q_hi, cal_y, np.full(2000, -1.645), np.full(2000, 1.645),
                        alpha=0.1, gamma=0.005, window=1000, available_at=avail)
    below, above = np.mean(y < r["lo"]), np.mean(y > r["hi"])
    assert abs(below - 0.05) < 0.015 and abs(above - 0.05) < 0.015
    assert abs(np.mean((y >= r["lo"]) & (y <= r["hi"])) - 0.9) < 0.02
    # symmetric ACI fixes the same drift by widening both sides: lopsided misses
    lo, hi, _ = aci_cqr(y, q_lo, q_hi, np.maximum(-1.645 - cal_y, cal_y - 1.645), 0.1, window=1000)
    assert np.mean(y < lo) > 2 * np.mean(y > hi)


def test_delayed_aci_never_uses_an_outcome_before_it_is_available():
    """Changing outcomes at or after step t cannot change the bound at t,
    and with delay d it cannot change the bounds at t+1 .. t+d-1 either."""
    rng = np.random.default_rng(4)
    n, d, t = 400, 5, 200
    y = rng.normal(size=n)
    bound = np.zeros(n)
    init = rng.normal(size=300)
    avail = np.arange(n) + d
    q1, a1 = aci_one_sided(y, bound, "upper", init, 0.05, gamma=0.05, window=200, available_at=avail)
    y2 = y.copy()
    y2[t:] += 50.0  # huge misses from step t on
    q2, a2 = aci_one_sided(y2, bound, "upper", init, 0.05, gamma=0.05, window=200, available_at=avail)
    assert np.array_equal(q1[: t + d], q2[: t + d])
    assert np.array_equal(a1[: t + d], a2[: t + d])
    assert not np.array_equal(q1[t + d:], q2[t + d:])  # ... but it does react once known


def test_delayed_aci_rejects_look_ahead_and_holds_back_late_init_scores():
    y, b = np.zeros(10), np.zeros(10)
    with pytest.raises(ValueError):
        aci_one_sided(y, b, "upper", np.ones(5), 0.1, available_at=np.arange(10))  # same-step use
    # an initial score that is only known from step 3 does not shape steps 0-2
    late = np.r_[np.zeros(50), np.full(50, 3)]
    q_a, _ = aci_one_sided(y, b, "upper", np.r_[np.zeros(50), np.full(50, 100.0)], 0.05,
                           available_at=np.arange(10) + 20, init_available_at=late)
    q_b, _ = aci_one_sided(y, b, "upper", np.zeros(50), 0.05, available_at=np.arange(10) + 20)
    assert np.array_equal(q_a[:3], q_b[:3])
    assert q_a[3] == 100.0
