"""Invariants of the synthetic-noise stress-test artifacts (python -m uaagent.noise).

The Noise stress test page reads these files; the checks below pin the
properties its narrative rests on and their consistency with the main
pipeline artifacts.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from uaagent.marine import count_raises, episodes

ART = Path(__file__).resolve().parents[1] / "artifacts"


@pytest.fixture(scope="module")
def nm() -> dict:
    return json.loads((ART / "noise_metrics.json").read_text())


def _at(rows: list[dict], level: float) -> dict:
    return next(r for r in rows if r["level"] == level)


def test_marine_1x_reproduces_main_pipeline(nm):
    """Common random numbers: the 1x level is the main pipeline, exactly."""
    mm = json.loads((ART / "marine_metrics.json").read_text())
    for t in ("kMc", "kMt"):
        main = mm["targets"][t]["test"]
        for scen in ("matched", "recal", "stale"):
            r = _at(nm["marine"]["targets"][t]["test"][scen], 1.0)
            assert r["coverage"] == pytest.approx(main["coverage_adaptive"], abs=1e-12)
            assert r["mean_width"] == pytest.approx(main["mean_width_adaptive"], rel=1e-9)
            assert r["ua_false_alarm_rate"] == pytest.approx(
                main["ua_false_alarm_rate"], abs=1e-12)
            assert r["naive_false_alarm_rate"] == pytest.approx(
                main["naive_false_alarm_rate"], abs=1e-12)
        v = _at(nm["marine"]["targets"][t]["voyage"]["matched"], 1.0)
        ep = mm["targets"][t]["voyage"]["episodes"]
        assert v["coverage"] == pytest.approx(
            mm["targets"][t]["voyage"]["coverage_adaptive"], abs=1e-12)
        for key in ("naive", "ua_watch", "ua_confirmed"):
            assert v[key]["n_raises"] == ep[key]["n_raises"]
            assert v[key]["n_raises_while_healthy"] == ep[key]["n_false_raises"]
            assert v[key]["hours_alerting_while_healthy"] == ep[key]["steps_in_false_alarm"]


def test_stale_calibration_loses_coverage_and_recalibration_restores_it(nm):
    for t in ("kMc", "kMt"):
        test = nm["marine"]["targets"][t]["test"]
        stale = [r["coverage"] for r in test["stale"] if r["level"] >= 1.0]
        assert all(a > b for a, b in zip(stale, stale[1:])), stale
        assert _at(test["stale"], 8.0)["coverage"] < 0.5
        for scen in ("matched", "recal"):
            assert all(abs(r["coverage"] - 0.9) < 0.04 for r in test[scen]), scen
        # noise is paid for in width once recalibrated
        widths = [r["mean_width"] for r in test["matched"]]
        assert all(a < b for a, b in zip(widths, widths[1:]))


def test_recalibrated_agent_never_confirms_on_a_healthy_compressor(nm):
    rows = nm["marine"]["targets"]["kMc"]["voyage"]["matched"]
    assert all(r["ua_confirmed"]["n_raises_while_healthy"] == 0 for r in rows)
    assert _at(rows, 8.0)["naive"]["n_raises_while_healthy"] > 0


def test_voyage_trace_reproduces_alert_counts(nm):
    """The page draws markers from the CSV and quotes counts from the JSON."""
    trace = pd.read_csv(ART / "noise_marine_voyage.csv")
    truth = pd.read_csv(ART / "marine_voyage.csv")["kMc"].to_numpy()
    thr = nm["marine"]["thresholds"]["kMc"]
    bad = truth < thr
    assert sorted(trace["level"].unique()) == nm["marine"]["levels"]
    for scen in ("matched", "stale"):
        for r in nm["marine"]["targets"]["kMc"]["voyage"][scen]:
            d = trace[trace["level"] == r["level"]].sort_values("step")
            assert len(d) == len(truth)
            mu, lo, hi = (d[f"{c}_{scen}"].to_numpy() for c in ("mu", "lo", "hi"))
            for key, flag in (("naive", mu < thr), ("ua_watch", lo < thr),
                              ("ua_confirmed", hi < thr)):
                raises = count_raises(episodes(flag))
                assert len(raises) == r[key]["n_raises"], (scen, r["level"], key)
                assert sum(1 for s in raises if not bad[s]) == \
                    r[key]["n_raises_while_healthy"], (scen, r["level"], key)


def test_bias_grid_is_complete(nm):
    mar = nm["marine"]
    for t in ("kMc", "kMt"):
        cells = {(r["sensor"], r["bias"]) for r in mar["targets"][t]["bias"]}
        sensors = {s for s, _ in cells}
        assert len(cells) == len(sensors) * len(mar["bias_levels"])


def test_energy_clean_level_reproduces_main_pipeline(nm):
    em = json.loads((ART / "energy_metrics.json").read_text())
    r = _at(nm["energy"]["sweep"]["stale"], 0.0)
    assert r["mae"] == pytest.approx(em["accuracy"]["mae_model"], rel=1e-9)
    assert r["coverage_static"] == pytest.approx(em["coverage"]["cqr_static"], abs=1e-12)
    assert r["coverage_aci"] == pytest.approx(em["coverage"]["cqr_aci"], abs=1e-12)
    assert r["wide_interval_share"] == pytest.approx(
        em["alerts"]["uncertainty_high"]["share_of_hours"], abs=1e-12)
    assert _at(nm["energy"]["sweep"]["matched"], 0.0) == r


def test_adaptive_band_holds_coverage_under_noise_and_fault(nm):
    en = nm["energy"]
    for scen in ("stale", "matched"):
        assert all(abs(r["coverage_aci"] - 0.9) < 0.01 for r in en["sweep"][scen])
    static = [r["coverage_static"] for r in en["sweep"]["stale"]]
    assert all(a >= b for a, b in zip(static, static[1:]))
    f = en["fault"]
    during, clean = f["during"], f["same_weeks_without_fault"]
    assert during["coverage_aci"] > during["coverage_static"] + 0.1
    assert during["width_aci"] > 1.5 * clean["width_aci"]
    assert during["wide_interval_share"] > clean["wide_interval_share"]


def test_fault_series_marks_the_fault_window(nm):
    f = nm["energy"]["fault"]
    daily = pd.read_csv(ART / "noise_energy_fault.csv", parse_dates=["date"])
    flagged = daily.loc[daily["in_fault"], "date"]
    assert flagged.min() == pd.Timestamp(f["start"])
    # days are keyed by target time, 3 h after the decision, so the last
    # faulty decisions spill into the end date
    assert flagged.max() <= pd.Timestamp(f["end"])
    assert 7 * f["weeks"] <= len(flagged) <= 7 * f["weeks"] + 1
