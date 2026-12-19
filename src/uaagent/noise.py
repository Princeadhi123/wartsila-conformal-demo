"""Synthetic-noise stress test for both tracks: python -m uaagent.noise

Real telemetry is messier than the public datasets used in the demo:
sensors age and drift, feeds freeze or drop out, readings get noisier.
This study corrupts the model INPUTS on purpose, at controlled strengths,
and re-measures accuracy, interval honesty (empirical coverage of the stated
90 % interval) and alert quality on held-out data. The quantities being
predicted - the simulator's true decay coefficients and the realised
residual load - are never corrupted.

Marine, random sensor noise. The documented instrument-class noise
(marine.NOISE_REL, "1x") is scaled by k in MARINE_LEVELS with common random
numbers: one set of standard-normal draws is reused for every k, and k = 1
reproduces the main marine pipeline exactly. Three calibration scenarios:
  matched  ensemble retrained and conformal layer calibrated at k
  recal    ensemble kept from 1x, only the conformal layer recalibrated at k
  stale    ensemble and conformal layer both from 1x: the sensors degraded
           after deployment and nobody recalibrated
Marine, one biased sensor. With the 1x model, one channel at a time reads
BIAS_LEVELS off (random noise stays at 1x).

Energy, noisy telemetry. Gaussian measurement noise (sigma = a share of the
reading) on the load and wind feeds the forecaster sees at decision time.
  stale    models and calibration from clean history (static CQR vs ACI)
  matched  models retrained and calibrated on equally noisy history
Energy, a feed fault. For six weeks of the test period the load and wind
feeds are noisy and intermittently frozen (the last value repeats); a fixed
(static CQR) band vs online adaptive conformal (ACI) over time.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import conformal as cp
from . import energy as en
from . import marine as ma
from .data import ARTIFACTS, MARINE_SENSORS, load_energy, load_marine

SEED = 7
MARINE_LEVELS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
MARINE_SCENARIOS = {
    "matched": "Ensemble retrained and conformal layer recalibrated at this noise level.",
    "recal": "Ensemble trained at 1x; only the conformal layer recalibrated at this noise level.",
    "stale": "Ensemble and conformal layer from 1x: sensors degraded after deployment, nobody recalibrated.",
}
BIAS_LEVELS = [-0.02, -0.01, -0.005, 0.005, 0.01, 0.02]
VOYAGE_TARGET = "kMc"
ENERGY_LEVELS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]
ENERGY_SCENARIOS = {
    "stale": "Models and calibration from clean 2015-2018 history; noisy feeds from 2019.",
    "matched": "Models retrained and calibrated on history with the same feed noise.",
}
FAULT = {
    "start": "2019-10-07",
    "weeks": 6,
    "sigma": 0.03,              # measurement noise on load and wind during the fault
    "freeze_start_prob": 0.04,  # per hour, chance that a feed freezes (outside a freeze)
    "freeze_mean_hours": 12,    # mean length of a freeze (geometric)
}
ROLL_H = 24 * 7  # rolling window for the fault-episode time series


# ---------------------------------------------------------------------------
# Marine
# ---------------------------------------------------------------------------

def _rate(flag: np.ndarray, mask: np.ndarray) -> float | None:
    return float(flag[mask].mean()) if mask.any() else None


def alert_quality(y, mu, lo, hi, thr: float) -> dict:
    """Interval and per-sample alert metrics, defined as in marine.run()."""
    y, mu, lo, hi = (np.asarray(a, dtype=float) for a in (y, mu, lo, hi))
    bad = y < thr
    naive, confirmed, watch_or_conf = mu < thr, hi < thr, lo < thr
    return {
        "coverage": cp.coverage(y, lo, hi),
        "mean_width": float(np.mean(hi - lo)),
        "rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
        "naive_false_alarm_rate": _rate(naive, ~bad),
        "ua_false_alarm_rate": _rate(confirmed, ~bad),
        "naive_detection_rate": _rate(naive, bad),
        "ua_confirmed_detection_rate": _rate(confirmed, bad),
        "ua_watch_or_confirmed_detection_rate": _rate(watch_or_conf, bad),
    }


def voyage_alerts(y, mu, lo, hi, thr: float) -> dict:
    """Debounced alert episodes over the replay voyage (same rules as the console)."""
    y, mu, lo, hi = (np.asarray(a, dtype=float) for a in (y, mu, lo, hi))
    bad = y < thr
    out: dict = {"coverage": cp.coverage(y, lo, hi)}
    for name, flag in (("naive", mu < thr), ("ua_watch", lo < thr), ("ua_confirmed", hi < thr)):
        state = ma.episodes(flag)
        raises = ma.count_raises(state)
        out[name] = {
            "n_raises": len(raises),
            "n_raises_while_healthy": sum(1 for r in raises if not bad[r]),
            "hours_alerting_while_healthy": int((state & ~bad).sum()),
        }
    return out


def _conformal_q(predict, cal: pd.DataFrame, target: str) -> float:
    mu, s = predict(cal)
    return cp.conformal_quantile(cp.normalized_scores(cal[target], mu, s), ma.ALPHA)


def marine_study() -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(ma.SEED)
    clean = load_marine()
    voyage = ma.make_voyage(rng)
    cells = set(zip(voyage.kMc, voyage.kMt))
    in_voyage = np.array([(a, b) in cells for a, b in zip(clean.kMc, clean.kMt)])
    base = clean[~in_voyage]
    z_pool = ma.noise_draws(base, rng)          # same draws as the main pipeline
    voy_clean = voyage.merge(clean, on=["v", "kMc", "kMt"], how="left", validate="many_to_one")
    z_voy = ma.noise_draws(voy_clean, rng)

    def split(k: float):
        pool = ma.apply_noise(base, z_pool, k).sample(frac=1.0, random_state=ma.SEED).reset_index(drop=True)
        n = len(pool)
        i1, i2, i3 = int(0.50 * n), int(0.65 * n), int(0.80 * n)
        return pool[:i1], pool[i1:i2], pool[i2:i3], pool[i3:].copy()

    splits = {k: split(k) for k in MARINE_LEVELS}
    voys = {k: ma.apply_noise(voy_clean, z_voy, k) for k in MARINE_LEVELS}

    out: dict = {
        "levels": MARINE_LEVELS, "base_noise_rel": ma.NOISE_REL, "scenarios": MARINE_SCENARIOS,
        "thresholds": ma.THRESHOLDS, "bias_levels": BIAS_LEVELS, "voyage_target": VOYAGE_TARGET,
        "targets": {},
    }
    trace_cols: dict[str, list] = {}
    for target, thr in ma.THRESHOLDS.items():
        tr1, sg1, ca1, te1 = splits[1.0]
        p1, _ = ma.fit_health_model(tr1, sg1, target)
        q1 = _conformal_q(p1, ca1, target)
        test_res = {s: [] for s in MARINE_SCENARIOS}
        voy_res = {s: [] for s in MARINE_SCENARIOS}
        for k in MARINE_LEVELS:
            tr, sg, ca, te = splits[k]
            pk = p1 if k == 1.0 else ma.fit_health_model(tr, sg, target)[0]
            q = {"matched": _conformal_q(pk, ca, target), "recal": _conformal_q(p1, ca, target), "stale": q1}
            model = {"matched": pk, "recal": p1, "stale": p1}
            vk = voys[k]
            for scen in MARINE_SCENARIOS:
                mu, s = model[scen](te)
                lo, hi = cp.interval_normalized(mu, s, q[scen])
                test_res[scen].append({"level": k, "q": q[scen],
                                       **alert_quality(te[target], mu, lo, hi, thr)})
                mu_v, s_v = model[scen](vk)
                lo_v, hi_v = cp.interval_normalized(mu_v, s_v, q[scen])
                voy_res[scen].append({"level": k, **voyage_alerts(vk[target], mu_v, lo_v, hi_v, thr)})
                if target == VOYAGE_TARGET and scen in ("matched", "stale"):
                    trace_cols.setdefault(f"mu_{scen}", []).append(mu_v)
                    trace_cols.setdefault(f"lo_{scen}", []).append(lo_v)
                    trace_cols.setdefault(f"hi_{scen}", []).append(hi_v)
            if target == VOYAGE_TARGET:
                trace_cols.setdefault("level", []).append(np.full(len(vk), k))
                trace_cols.setdefault("step", []).append(vk["step"].to_numpy())
                trace_cols.setdefault("T48", []).append(vk["T48"].to_numpy())

        # one biased channel at a time, 1x random noise, 1x model and calibration
        y1 = te1[target]
        bias = []
        for sensor in MARINE_SENSORS:
            for b in BIAS_LEVELS:
                te = te1.copy()
                te[sensor] = te1[sensor] * (1 + b)
                mu, s = p1(te)
                lo, hi = cp.interval_normalized(mu, s, q1)
                bias.append({"sensor": sensor, "bias": b, **alert_quality(y1, mu, lo, hi, thr)})
        out["targets"][target] = {"threshold": thr, "test": test_res, "voyage": voy_res, "bias": bias}

    traces = pd.DataFrame({c: np.concatenate(v) for c, v in trace_cols.items()})
    traces["level"] = traces["level"].astype(float)
    traces["step"] = traces["step"].astype(int)
    return out, traces[["level", "step", "T48", "mu_matched", "lo_matched", "hi_matched",
                        "mu_stale", "lo_stale", "hi_stale"]]


# ---------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------

def _freeze_mask(active: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Intermittent freezes inside `active`: start w.p. p per hour, geometric length."""
    p, mean_len = FAULT["freeze_start_prob"], FAULT["freeze_mean_hours"]
    m = np.zeros(len(active), dtype=bool)
    i = 0
    while i < len(active):
        if active[i] and rng.random() < p:
            n = int(rng.geometric(1.0 / mean_len))
            m[i:i + n] = True
            i += n
        else:
            i += 1
    return m & active


def energy_study() -> tuple[dict, pd.DataFrame]:
    raw = load_energy()
    y_true = (raw["load"] - raw["wind"]).shift(-en.HORIZON)
    rng = np.random.default_rng(SEED)
    z_load, z_wind = rng.standard_normal(len(raw)), rng.standard_normal(len(raw))

    def frame(obs: pd.DataFrame) -> pd.DataFrame:
        X = en.build_features(obs)      # features as the forecaster sees them
        X["y"] = y_true.loc[X.index].to_numpy()  # scored against the clean outcome
        return X

    def noisy(mask: np.ndarray | None, sigma: float) -> pd.DataFrame:
        on = np.ones(len(raw), dtype=bool) if mask is None else mask
        obs = raw.copy()
        obs.loc[on, "load"] = raw.loc[on, "load"] * (1 + sigma * z_load[on])
        obs.loc[on, "wind"] = raw.loc[on, "wind"] * (1 + sigma * z_wind[on])
        return obs

    clean_X = frame(raw)
    feats = en.feature_columns(clean_X)
    tr0, ca0, te0 = en.split_by_year(clean_X)
    m0 = en.fit_models(tr0, feats)

    def evaluate(models: dict, cal: pd.DataFrame, test: pd.DataFrame) -> dict:
        qlo_c, _, qhi_c = en.predict_quantiles(models, cal, feats)
        qlo, mid, qhi = en.predict_quantiles(models, test, feats)
        y = test["y"].to_numpy()
        scores = cp.cqr_scores(cal["y"].to_numpy(), qlo_c, qhi_c)
        q_static = cp.conformal_quantile(scores, en.ALPHA)
        lo_s, hi_s = cp.interval_cqr(qlo, qhi, q_static)
        # the same drift-adaptive band as energy.run(): two one-sided processes whose
        # outcomes enter only once they would have been published
        lag = en.FEEDBACK_DELAY_H - en.HORIZON
        r = cp.aci_cqr_delayed(y, qlo, qhi, cal["y"].to_numpy(), qlo_c, qhi_c, en.ALPHA,
                               gamma=en.ACI_GAMMA, window=en.ACI_WINDOW,
                               available_at=en.availability_steps(test.index, test["target_time"], lag),
                               init_available_at=en.availability_steps(test.index, cal["target_time"], lag))
        lo_a, hi_a = r["lo"], r["hi"]
        # the energy console's "forecast uncertainty high" reference, as in energy.run()
        width_ref = float(np.quantile((qhi_c - qlo_c) + 2 * q_static, 0.95))
        return {"y": y, "mid": mid, "qlo": qlo, "qhi": qhi, "lo_s": lo_s, "hi_s": hi_s, "lo_a": lo_a, "hi_a": hi_a,
                "width_ref": width_ref}

    def summary(r: dict, idx=slice(None)) -> dict:
        y = r["y"][idx]
        return {
            "mae": float(np.mean(np.abs(y - r["mid"][idx]))),
            "coverage_raw": cp.coverage(y, r["qlo"][idx], r["qhi"][idx]),
            "coverage_static": cp.coverage(y, r["lo_s"][idx], r["hi_s"][idx]),
            "coverage_aci": cp.coverage(y, r["lo_a"][idx], r["hi_a"][idx]),
            "width_static": float(np.mean(r["hi_s"][idx] - r["lo_s"][idx])),
            "width_aci": float(np.mean(r["hi_a"][idx] - r["lo_a"][idx])),
            # share of hours the agent would flag "forecast uncertainty high"
            "wide_interval_share": float(np.mean((r["hi_a"][idx] - r["lo_a"][idx]) > r["width_ref"])),
        }

    sweep = {s: [] for s in ENERGY_SCENARIOS}
    clean_run = None
    for sigma in ENERGY_LEVELS:
        X = frame(noisy(None, sigma)) if sigma else clean_X
        assert X.index.equals(clean_X.index), "noise must not change which hours are usable"
        tr, ca, te = en.split_by_year(X)
        stale = evaluate(m0, ca0, te)
        matched = evaluate(en.fit_models(tr, feats), ca, te) if sigma else stale
        if not sigma:
            clean_run = stale
        sweep["stale"].append({"level": sigma, **summary(stale)})
        sweep["matched"].append({"level": sigma, **summary(matched)})

    # --- a six-week feed fault: noisy and intermittently frozen feeds ---------
    t0 = pd.Timestamp(FAULT["start"], tz="UTC")
    t1 = t0 + pd.Timedelta(weeks=FAULT["weeks"])
    on = np.asarray((raw.index >= t0) & (raw.index < t1))
    obs = noisy(on, FAULT["sigma"])
    frng = np.random.default_rng(SEED + 1)
    frozen_share = {}
    for col in ("load", "wind"):
        fm = _freeze_mask(on & raw[col].notna().to_numpy(), frng)
        stale_val = obs[col].where(~fm).ffill()
        fm &= stale_val.notna().to_numpy()
        obs.loc[fm, col] = stale_val[fm]
        frozen_share[col] = float(fm[on].mean())
    X_f = frame(obs)
    assert X_f.index.equals(clean_X.index), "the fault must not change which hours are usable"
    _, _, te_f = en.split_by_year(X_f)
    fault_run = evaluate(m0, ca0, te_f)
    decision = te_f.index
    in_fault = np.asarray((decision >= t0) & (decision < t1))

    def rolling(r: dict) -> pd.DataFrame:
        y = r["y"]
        roll = lambda a: pd.Series(a).rolling(ROLL_H, min_periods=ROLL_H // 2).mean().to_numpy()  # noqa: E731
        return pd.DataFrame({
            "cov_static": roll(((y >= r["lo_s"]) & (y <= r["hi_s"])).astype(float)),
            "cov_aci": roll(((y >= r["lo_a"]) & (y <= r["hi_a"])).astype(float)),
            "width_static": roll(r["hi_s"] - r["lo_s"]),
            "width_aci": roll(r["hi_a"] - r["lo_a"]),
            "mae": roll(np.abs(y - r["mid"])),
        })

    hourly = pd.concat([rolling(fault_run), rolling(clean_run).add_suffix("_nofault")], axis=1)
    hourly.insert(0, "in_fault", in_fault)
    hourly.insert(0, "target_time", pd.DatetimeIndex(te_f["target_time"]))
    # one row per day: the rolling values at the day's last hour; in_fault if any hour of the day was
    day = hourly["target_time"].dt.floor("D")
    daily = hourly.groupby(day).last()
    daily["in_fault"] = hourly.groupby(day)["in_fault"].any()
    daily = daily.drop(columns="target_time").rename_axis("date").reset_index()
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")

    out = {
        "levels": ENERGY_LEVELS,
        "noise": "Gaussian measurement noise, sigma = level x reading, on the load and wind feeds",
        "scenarios": ENERGY_SCENARIOS,
        "horizon_h": en.HORIZON, "alpha": en.ALPHA,
        "sweep": sweep,
        "fault": {
            **FAULT, "end": str(t1.date()), "rolling_window_h": ROLL_H,
            "frozen_share_of_hours": frozen_share,
            "during": summary(fault_run, in_fault),
            "same_weeks_without_fault": summary(clean_run, in_fault),
            "after_6_weeks": summary(fault_run, np.asarray((decision >= t1) & (decision < t1 + pd.Timedelta(weeks=6)))),
        },
    }
    return out, daily


def run() -> dict:
    marine, traces = marine_study()
    energy, daily = energy_study()
    metrics = {"seed": SEED, "marine": marine, "energy": energy}
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "noise_metrics.json").write_text(json.dumps(metrics, indent=2))
    traces.to_csv(ARTIFACTS / "noise_marine_voyage.csv", index=False, float_format="%.6g")
    daily.to_csv(ARTIFACTS / "noise_energy_fault.csv", index=False, float_format="%.6g")
    return metrics


if __name__ == "__main__":
    m = run()
    for t, tm in m["marine"]["targets"].items():
        df = pd.concat({s: pd.DataFrame(v).set_index("level") for s, v in tm["test"].items()}, axis=1)
        print(t, "\n", df.xs("coverage", axis=1, level=1).round(3).to_string())
    for s, v in m["energy"]["sweep"].items():
        print("energy", s, "\n", pd.DataFrame(v).round(3).to_string())
    print(json.dumps(m["energy"]["fault"], indent=1))
