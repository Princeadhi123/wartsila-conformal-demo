"""Energy track: uncertainty-aware residual-load forecast and reserve sizing.

Target: Finnish residual load (load - onshore wind) HORIZON hours ahead.
Model:  LightGBM quantile regression (5 % / 50 % / 95 %), conformalized (CQR).
Online: two one-sided adaptive conformal (ACI) processes, one per side of the
        band, each fed only with outcomes that would already be published.
Decision: how much fast-start reserve to hold above the scheduled (median)
          forecast - a fixed MW rule vs. the adaptive 95 % upper bound - and
          when to warn that committed capacity may fall short.

Run with `python -m uaagent.energy`. Strictly chronological split:
train 2015-2017, calibration 2018, test 2019-01 .. 2020-09.
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import conformal as cp
from .data import ARTIFACTS, load_energy
from .marine import count_raises, episodes

SEED = 7
ALPHA = 0.10
HORIZON = 3
UNIT_MW = 20.0  # illustrative fast-start unit size used to express reserve in "units"
ACI_GAMMA = 0.005
ACI_WINDOW = 24 * 60
# An outcome for target hour T (timestamps mark the start of the hour) is complete at T + 1 h and
# published up to 1 h later, so the row decided at t can feed the adaptive update from t + HORIZON + 2 h.
FEEDBACK_DELAY_H = HORIZON + 2
ALPHA_GRID = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
PERSIST = 2  # alert debounce: raise / clear after 2 consecutive hours
# Shortfall-risk alert tiers, as multiples of the usual shortfall rate in the calibration year
RISK_WATCH_X, RISK_CONFIRM_X = 2.0, 3.0
FLAT_RUN_H = 4  # >= this many identical hourly "actual" values = frozen source data
def build_features(df: pd.DataFrame, h: int = HORIZON) -> pd.DataFrame:
    """Row at time t (decision time) -> features known at t, target at t + h."""
    res = df["load"] - df["wind"]
    X = pd.DataFrame(index=df.index)
    for lag in [0, 1, 2, 3, 6]:
        X[f"res_lag{lag}"] = res.shift(lag)
        X[f"wind_lag{lag}"] = df["wind"].shift(lag)
    X["load_lag0"] = df["load"]
    X["res_d1"] = res - res.shift(1)
    X["res_d3"] = res - res.shift(3)
    X["wind_d1"] = df["wind"] - df["wind"].shift(1)
    X["wind_d3"] = df["wind"] - df["wind"].shift(3)
    X["wind_std6"] = df["wind"].rolling(6).std()
    # same target hour yesterday / last week (already observed at t because h < 24)
    X["res_same_hour_d1"] = res.shift(24 - h)
    X["res_same_hour_d7"] = res.shift(168 - h)
    # published day-ahead load forecast for the target hour and for now
    X["da_fc_target"] = df["load_da_forecast"].shift(-h)
    X["da_fc_err_now"] = df["load"] - df["load_da_forecast"]
    tt = df.index + pd.Timedelta(hours=h)
    X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * tt.hour / 24), np.cos(2 * np.pi * tt.hour / 24)
    X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * tt.dayofyear / 365.25), np.cos(2 * np.pi * tt.dayofyear / 365.25)
    X["dow"] = tt.dayofweek
    X["y"] = res.shift(-h)
    X["wind_now"] = df["wind"]
    X["target_time"] = tt
    return X.dropna()


# Hyper-parameters were selected by pinball loss on 2017 (models fitted on 2015-2016), i.e. without
# touching the calibration or test periods; the final models are refitted on 2015-2017.
MEDIAN_PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=40)
TAIL_PARAMS = dict(n_estimators=800, learning_rate=0.02, num_leaves=15, min_child_samples=200, reg_lambda=5)


def fit_quantile(X: pd.DataFrame, y: pd.Series, q: float) -> lgb.LGBMRegressor:
    params = MEDIAN_PARAMS if q == 0.5 else TAIL_PARAMS
    m = lgb.LGBMRegressor(objective="quantile", alpha=q, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          random_state=SEED, verbose=-1, deterministic=True, force_row_wise=True, n_jobs=1,
                          **params)
    return m.fit(X, y)


QUANTILES = (ALPHA / 2, 0.5, 1 - ALPHA / 2)


def feature_columns(data: pd.DataFrame) -> list[str]:
    return [c for c in data.columns if c not in ("y", "wind_now", "target_time")]


def split_by_year(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split on target time: train 2015-2017, calibration 2018, test 2019+."""
    tt = pd.DatetimeIndex(data["target_time"])
    return data[tt.year <= 2017], data[tt.year == 2018], data[tt.year >= 2019].copy()


def fit_models(train: pd.DataFrame, feats: list[str]) -> dict:
    return {q: fit_quantile(train[feats], train["y"], q) for q in QUANTILES}


def predict_quantiles(models: dict, df: pd.DataFrame, feats: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lower 5 %, median, upper 95 %) with the bounds ordered around the median."""
    lo, mid, hi = (models[q].predict(df[feats]) for q in QUANTILES)
    return np.minimum(lo, mid), mid, np.maximum(hi, mid)


def reserve_stats(y: np.ndarray, scheduled: np.ndarray, reserve: np.ndarray) -> dict:
    short = y - (scheduled + reserve)
    return {
        "mean_reserve_mw": float(np.mean(reserve)),
        "shortfall_frequency": float(np.mean(short > 0)),
        "mean_shortfall_mw_when_short": float(short[short > 0].mean()) if (short > 0).any() else 0.0,
        "p99_shortfall_mw": float(np.quantile(np.maximum(short, 0), 0.99)),
        "max_shortfall_mw": float(max(short.max(), 0)),
    }




def availability_steps(decision_times: pd.DatetimeIndex, target_times, delay_after_target_h: int) -> np.ndarray:
    """First step (index into `decision_times`) at which each row's outcome is known."""
    known = pd.DatetimeIndex(target_times) + pd.Timedelta(hours=delay_after_target_h)
    return np.searchsorted(pd.DatetimeIndex(decision_times).asi8, known.asi8, side="left")


def flat_runs(values: np.ndarray, min_len: int = FLAT_RUN_H) -> np.ndarray:
    """True where a value sits in a run of >= min_len identical consecutive values (a frozen feed)."""
    v = pd.Series(np.asarray(values, dtype=float))
    run = (v != v.shift()).cumsum()
    return (v.groupby(run).transform("size") >= min_len).to_numpy() & v.notna().to_numpy()


def risk_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Shortfall-risk inputs known at decision time t (frame indexed by hourly decision time).

    Needs y, mid, q_hi, committed, wind_std6 and target_time. Outcomes enter only
    once published (FEEDBACK_DELAY_H after the decision; 24 h for "same hour yesterday").
    """
    f = frame.asfreq("h")
    err = f["y"] - f["mid"]
    short = (f["y"] > f["committed"]).astype(float).where(f["y"].notna())
    hour = pd.DatetimeIndex(f.index + pd.Timedelta(hours=HORIZON)).hour.to_numpy()
    X = pd.DataFrame({
        "spread": (f["q_hi"] - f["mid"]) / 100,                  # model's own upper-tail width
        "hour_s1": np.sin(2 * np.pi * hour / 24), "hour_c1": np.cos(2 * np.pi * hour / 24),
        "hour_s2": np.sin(4 * np.pi * hour / 24), "hour_c2": np.cos(4 * np.pi * hour / 24),
        "short_same_hour_d1": short.shift(24),                    # did this hour run short yesterday?
        "err_same_hour_d1": (err.shift(24) / 100).clip(-5, 5),
        "short_rate_24h": short.rolling(24, min_periods=1).mean().shift(FEEDBACK_DELAY_H),
        "wind_std6": f["wind_std6"] / 100,
    }, index=f.index)
    return X.fillna(0.0).loc[frame.index]


def _eval_flag(flag: np.ndarray, event: np.ndarray) -> dict:
    flag, event = np.asarray(flag, bool), np.asarray(event, bool)
    prec = float(event[flag].mean()) if flag.any() else None
    other = float(event[~flag].mean()) if (~flag).any() else None
    return {
        "hours": int(flag.sum()), "share_of_hours": float(flag.mean()),
        "precision": prec,                                   # shortfall rate in flagged hours
        "shortfall_rate_when_not_flagged": other,
        "recall": float(flag[event].mean()) if event.any() else None,  # share of shortfall hours flagged
        "lift": (prec / float(event.mean())) if (prec is not None and event.any()) else None,
    }


def _alert_stats(test: pd.DataFrame, reserve_ref: float, width_ref: float) -> dict:
    """What actually happened in flagged vs. un-flagged hours (event: load exceeds committed capacity)."""
    short = test["shortfall_static"].to_numpy() > 0
    under = np.maximum(test["y"] - test["mid"], 0)  # realised under-forecast [MW]
    out = {"reserve_ref_mw": reserve_ref, "width_ref_mw": width_ref, "base_rate_fixed_rule_shortfall": float(short.mean()),
           "mean_underforecast_mw_all_hours": float(under.mean())}
    weeks = len(test) / 168
    for flag in ("risk_watch", "risk_confirmed", "uncertainty_high"):
        f = test[flag].to_numpy(dtype=bool)
        state = episodes(f, persist=PERSIST)
        out[flag] = {
            "hours": int(f.sum()), "share_of_hours": float(f.mean()),
            "fixed_rule_shortfall_rate_when_flagged": float(short[f].mean()) if f.any() else None,
            "fixed_rule_shortfall_rate_when_not_flagged": float(short[~f].mean()),
            "share_of_fixed_rule_shortfalls_flagged": float(f[short].mean()),
            "share_of_fixed_rule_shortfall_mwh_flagged": float(test.loc[f, "shortfall_static"].sum() / test["shortfall_static"].sum()),
            "mean_abs_error_mw_when_flagged": float(np.abs(test["y"] - test["mid"])[f].mean()) if f.any() else None,
            "mean_abs_error_mw_when_not_flagged": float(np.abs(test["y"] - test["mid"])[~f].mean()),
            "alert_state": _eval_flag(state, short),        # debounced, as the operator sees it
            "raises_per_week": len(count_raises(state)) / weeks,
        }
    return out


def _side_misses(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict:
    return {"below": float(np.mean(y < lo)), "above": float(np.mean(y > hi))}


def _weekly(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, week: np.ndarray) -> dict:
    """Coverage per ISO week (weeks with >= 150 hours), the local view that ACI's long-run bound does not cover."""
    c = pd.Series((y >= lo) & (y <= hi)).groupby(week).agg(["mean", "size"])
    c = c[c["size"] >= 150]["mean"]
    return {"min": float(c.min()), "weeks_below_85pct": int((c < 0.85).sum()), "weeks": int(c.size)}


def _demo_event(test: pd.DataFrame) -> dict:
    """Replay start for the console: shortly before a reserve alert that precedes a real shortfall,
    away from frozen data. Chosen on test outcomes - it is a presentation choice, not an evaluation."""
    watch = episodes(test["risk_watch"].to_numpy(dtype=bool), persist=PERSIST)
    conf = test["risk_confirmed"].to_numpy(dtype=bool)
    short = test["shortfall_static"].to_numpy()
    flat = test["flat"].to_numpy(dtype=bool)
    n, best = len(test), None
    for s in count_raises(watch):
        if s < 24 * 5 or s + 24 * 9 >= n or flat[max(0, s - 96): s + 48].any():
            continue
        ahead = short[s + 1: s + 13]  # the shortfall must come after the alert, within 12 h
        if not (ahead > 0).any():
            continue
        key = (bool(conf[s]), float(ahead.max()))
        if best is None or key > best[0]:
            best = (key, s, s + 1 + int(ahead.argmax()))
    if best is None:  # no such event: fall back to the largest shortfall outside frozen data
        s = int(np.argmax(np.where(flat, 0, short)))
        best = ((False, float(short[s])), max(0, s - 6), s)
    _, s, peak = best
    dec = pd.DatetimeIndex(test.index)
    day0 = (dec[s] - pd.Timedelta(days=4)).normalize()
    return {
        "start": str(day0), "end": str(day0 + pd.Timedelta(days=13)),
        "default_time": str(dec[max(0, s - 8)]),             # two ticks before the alert at 4 h per tick
        "alert_time": str(dec[s]), "alert_state": "confirmed" if conf[s] else "watch",
        "shortfall_time": str(test["target_time"].iloc[peak]), "shortfall_mw": float(short[peak]),
    }


def run() -> dict:
    data = build_features(load_energy())
    feats = feature_columns(data)
    train, cal, test = split_by_year(data)

    models = fit_models(train, feats)
    qlo_c, mid_c, qhi_c = predict_quantiles(models, cal, feats)
    qlo, mid, qhi = predict_quantiles(models, test, feats)
    y_c, y = cal["y"].to_numpy(), test["y"].to_numpy()

    # --- intervals: raw -> static conformal (CQR on 2018) -> drift-adaptive -----------
    scores = cp.cqr_scores(y_c, qlo_c, qhi_c)
    q_static = cp.conformal_quantile(scores, ALPHA)
    lo_s, hi_s = cp.interval_cqr(qlo, qhi, q_static)
    # two one-sided ACI processes (alpha/2 each); each outcome enters only once it would be published
    avail = availability_steps(test.index, test["target_time"], FEEDBACK_DELAY_H - HORIZON)
    init_avail = availability_steps(test.index, cal["target_time"], FEEDBACK_DELAY_H - HORIZON)
    ad = cp.aci_cqr_delayed(y, qlo, qhi, y_c, qlo_c, qhi_c, ALPHA, gamma=ACI_GAMMA, window=ACI_WINDOW,
                            available_at=avail, init_available_at=init_avail)
    lo_a, hi_a = ad["lo"], ad["hi"]
    # the previous method (symmetric, outcomes used immediately), kept for comparison only
    lo_old, hi_old, _ = cp.aci_cqr(y, qlo, qhi, scores, ALPHA, gamma=ACI_GAMMA, window=ACI_WINDOW)
    # constant-width split band, for comparison
    q_split = cp.conformal_quantile(cp.split_scores(y_c, mid_c), ALPHA)

    # --- reserve: the adaptive upper process is a 95 % one-sided upper bound ------------
    upper95 = hi_a
    upper95_static = qhi + cp.conformal_quantile(y_c - qhi_c, ALPHA / 2)  # 2018-only reference
    err_c = y_c - mid_c
    static_reserve = float(np.quantile(err_c, 1 - ALPHA / 2))  # fixed MW covering 95 % of calibration-year errors
    dyn_reserve = np.maximum(upper95 - mid, 0)
    pers = test["res_lag0"].to_numpy()  # persistence baseline for context

    test["mid"], test["q_lo_raw"], test["q_hi_raw"] = mid, qlo, qhi
    test["lo_static"], test["hi_static"], test["lo"], test["hi"] = lo_s, hi_s, lo_a, hi_a
    test["upper95"] = upper95
    # committed capacity = scheduled generation (median) + the fixed reserve; the alert event is y > committed
    test["reserve_static"], test["reserve_dynamic"] = static_reserve, dyn_reserve
    test["reserve_ref"] = static_reserve
    test["committed_static"] = mid + static_reserve
    test["shortfall_static"] = np.maximum(y - (mid + static_reserve), 0)
    test["shortfall_dynamic"] = np.maximum(y - (mid + dyn_reserve), 0)
    width = hi_a - lo_a
    width_ref = float(np.quantile((qhi_c - qlo_c) + 2 * q_static, 0.95))
    test["width"] = width
    test["flat"] = flat_runs(y)

    # --- shortfall-risk alert: estimated chance that load exceeds committed capacity -----
    # fitted on 2018 only; tiers are fixed multiples of the 2018 shortfall rate (not tuned on test)
    cal_frame = pd.DataFrame({"y": y_c, "mid": mid_c, "q_hi": qhi_c, "committed": mid_c + static_reserve,
                              "wind_std6": cal["wind_std6"].to_numpy(), "target_time": cal["target_time"]}, index=cal.index)
    test_frame = pd.DataFrame({"y": y, "mid": mid, "q_hi": qhi, "committed": mid + static_reserve,
                               "wind_std6": test["wind_std6"].to_numpy(), "target_time": test["target_time"]}, index=test.index)
    Xr = risk_features(pd.concat([cal_frame, test_frame]))
    ev_c = y_c > mid_c + static_reserve
    risk_model = LogisticRegression(C=1.0, max_iter=2000).fit(Xr.loc[cal.index], ev_c)
    p_c = risk_model.predict_proba(Xr.loc[cal.index])[:, 1]
    p_t = risk_model.predict_proba(Xr.loc[test.index])[:, 1]
    base_c = float(ev_c.mean())
    p_watch, p_conf = RISK_WATCH_X * base_c, RISK_CONFIRM_X * base_c
    test["shortfall_prob"] = p_t
    test["risk_watch"] = p_t >= p_watch
    test["risk_confirmed"] = p_t >= p_conf
    test["uncertainty_high"] = width > width_ref

    def roll_cov(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        return pd.Series(((y >= lo) & (y <= hi)).astype(float)).rolling(24 * 30).mean().to_numpy()

    test["rollcov_static"], test["rollcov_aci"] = roll_cov(lo_s, hi_s), roll_cov(lo_a, hi_a)
    test["rollcov_raw"] = roll_cov(qlo, qhi)

    tt = pd.DatetimeIndex(test["target_time"])
    month = tt.tz_convert(None).to_period("M").astype(str)
    week = tt.strftime("%G-%V").to_numpy()
    by_month = [
        {"month": m,
         "coverage_raw": cp.coverage(y[idx], qlo[idx], qhi[idx]),
         "coverage_static": cp.coverage(y[idx], lo_s[idx], hi_s[idx]),
         "coverage_aci": cp.coverage(y[idx], lo_a[idx], hi_a[idx]),
         "width_aci": float(np.mean(width[idx])),
         "mean_reserve_dynamic": float(np.mean(dyn_reserve[idx]))}
        for m in sorted(set(month)) for idx in [np.flatnonzero(month == m)]
    ]

    # reserve comparison, incl. a fixed rule tuned (in hindsight, on test) to the same shortfall frequency
    dyn = reserve_stats(y, mid, dyn_reserve)
    stat = reserve_stats(y, mid, np.full_like(y, static_reserve))
    matched = float(np.quantile(y - mid, 1 - dyn["shortfall_frequency"]))
    stat_matched = reserve_stats(y, mid, np.full_like(y, matched))

    q_up_c = cp.conformal_quantile(y_c - qhi_c, ALPHA / 2)
    ref_old = float(np.quantile(np.maximum(qhi_c + q_up_c - mid_c, 0), 0.90))
    flag_old = (upper95_static - mid) > ref_old
    flat = test["flat"].to_numpy()
    run_id = (pd.Series(y) != pd.Series(y).shift()).cumsum().to_numpy()
    flat_list = [
        {"start": str(tt[idx[0]]), "end": str(tt[idx[-1]]), "hours": int(idx.size), "value_mw": float(y[idx[0]])}
        for r in np.unique(run_id[flat]) for idx in [np.flatnonzero(run_id == r)]
    ]
    short = test["shortfall_static"].to_numpy() > 0
    ok = ~flat
    bands = {"raw": (qlo, qhi), "static": (lo_s, hi_s), "adaptive": (lo_a, hi_a), "adaptive_previous_symmetric": (lo_old, hi_old)}

    metrics = {
        "alpha": ALPHA, "horizon_h": HORIZON, "unit_mw": UNIT_MW, "aci_gamma": ACI_GAMMA, "aci_window_h": ACI_WINDOW,
        "feedback_delay_h": FEEDBACK_DELAY_H,
        "adaptive_method": (f"two one-sided adaptive conformal processes (lower and upper, {ALPHA / 2:.0%} miss target each); "
                            f"an outcome updates them only {FEEDBACK_DELAY_H} h after the forecast is made"),
        "n": {"train": len(train), "calibration": len(cal), "test": len(test)},
        "periods": {"train": "2015-2017", "calibration": "2018", "test": f"{test['target_time'].iloc[0]} .. {test['target_time'].iloc[-1]}"},
        "accuracy": {
            "mae_model": float(np.mean(np.abs(y - mid))), "mae_persistence": float(np.mean(np.abs(y - pers))),
            "rmse_model": float(np.sqrt(np.mean((y - mid) ** 2))), "mean_residual_load_mw": float(np.mean(y)),
            "mean_bias_mw": float(np.mean(y - mid)),
        },
        "coverage": {
            "raw_quantile_regression": cp.coverage(y, qlo, qhi),
            "split_constant_width": cp.coverage(y, mid - q_split, mid + q_split),
            "cqr_static": cp.coverage(y, lo_s, hi_s),
            "cqr_aci": cp.coverage(y, lo_a, hi_a),
            "aci_previous_symmetric": cp.coverage(y, lo_old, hi_old),
            "upper95_one_sided": float(np.mean(y <= upper95)),
            "upper95_one_sided_static": float(np.mean(y <= upper95_static)),
        },
        # the three-step story shown in the app: raw -> static conformal -> drift-adaptive
        "coverage_steps": [
            {"step": "raw", "label": "Quantile model, uncalibrated", "coverage": cp.coverage(y, qlo, qhi)},
            {"step": "static", "label": "Static conformal (calibrated on 2018)", "coverage": cp.coverage(y, lo_s, hi_s)},
            {"step": "adaptive", "label": "Drift-adaptive conformal", "coverage": cp.coverage(y, lo_a, hi_a)},
        ],
        "misses": {k: _side_misses(y, lo, hi) for k, (lo, hi) in bands.items()},
        "weekly_coverage": {k: _weekly(y, lo, hi, week) for k, (lo, hi) in bands.items()},
        "aci_long_run_bound_pp": float(100 * (max(ALPHA / 2, 1 - ALPHA / 2) + ACI_GAMMA) / (ACI_GAMMA * len(y))),
        "mean_width_mw": {
            "raw_quantile_regression": float(np.mean(qhi - qlo)), "split_constant_width": float(2 * q_split),
            "cqr_static": float(np.mean(hi_s - lo_s)), "cqr_aci": float(np.mean(width)),
            "aci_previous_symmetric": float(np.mean(hi_old - lo_old)),
        },
        "worst_month_coverage": {k: float(min(b[k] for b in by_month)) for k in ("coverage_raw", "coverage_static", "coverage_aci")},
        "rolling30d_coverage_min": {
            "raw": float(np.nanmin(test["rollcov_raw"])), "static": float(np.nanmin(test["rollcov_static"])), "aci": float(np.nanmin(test["rollcov_aci"])),
        },
        "calibration_curve": [
            {"nominal": 1 - a, "cqr_static": cp.coverage(y, *cp.interval_cqr(qlo, qhi, cp.conformal_quantile(scores, a)))}
            for a in ALPHA_GRID
        ],
        "reserve": {
            "static_reserve_mw": static_reserve, "fixed_rule": stat, "conformal_dynamic": dyn,
            "fixed_rule_matched_to_dynamic_shortfall": {"reserve_mw": matched, **stat_matched},
            "dynamic_reserve_p05_p50_p95_mw": [float(v) for v in np.quantile(dyn_reserve, [0.05, 0.5, 0.95])],
        },
        "alerts": _alert_stats(test, static_reserve, width_ref),
        "reserve_alert": {
            "event": "load exceeds committed capacity (median forecast + fixed reserve)",
            "inputs": list(Xr.columns), "fitted_on": "2018",
            "base_rate_calibration_2018": base_c, "base_rate_test": float(short.mean()),
            "threshold_watch": p_watch, "threshold_confirmed": p_conf,
            "calibration_2018": {"watch": _eval_flag(p_c >= p_watch, ev_c), "confirmed": _eval_flag(p_c >= p_conf, ev_c)},
            "test": {"watch": _eval_flag(test["risk_watch"], short), "confirmed": _eval_flag(test["risk_confirmed"], short)},
            "test_without_frozen_hours": {"watch": _eval_flag(test["risk_watch"].to_numpy()[ok], short[ok]),
                                          "confirmed": _eval_flag(test["risk_confirmed"].to_numpy()[ok], short[ok])},
            # the previous rule: static 95 % upper bound above median + a 666-MW-style reference (90th pct of 2018 reserve)
            "previous_definition": {"reference_mw": ref_old,
                                    "own_event_test": _eval_flag(flag_old, y > mid + ref_old),
                                    "this_event_test": _eval_flag(flag_old, short)},
        },
        "data_quality": {"flat_run_min_h": FLAT_RUN_H, "flat_hours": int(flat.sum()), "flat_runs": flat_list},
        "by_month": by_month,
        "demo_window": _demo_event(test),
    }
    ARTIFACTS.mkdir(exist_ok=True)
    keep = ["target_time", "y", "mid", "q_lo_raw", "q_hi_raw", "lo_static", "hi_static", "lo", "hi", "upper95",
            "reserve_static", "reserve_dynamic", "reserve_ref", "committed_static", "shortfall_static", "shortfall_dynamic", "width",
            "shortfall_prob", "risk_watch", "risk_confirmed", "uncertainty_high", "flat",
            "rollcov_raw", "rollcov_static", "rollcov_aci", "wind_now", "res_lag0"]
    out = test[keep].copy()
    out.insert(0, "decision_time", test.index)
    out.to_csv(ARTIFACTS / "energy_test.csv", index=False)
    (ARTIFACTS / "energy_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    m = run()
    print(json.dumps({k: v for k, v in m.items() if k != "by_month"}, indent=1))
    print(pd.DataFrame(m["by_month"]).round(3).to_string())
