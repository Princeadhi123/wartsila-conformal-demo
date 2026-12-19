"""Energy track: artifacts, alert evaluation and the energy console's replay."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import common as C
import page_energy as PE
from uaagent import energy as en
from uaagent.alerts import energy_alerts
from uaagent.agent import LLMClient

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


@pytest.fixture(autouse=True)
def _no_real_llm(monkeypatch):
    monkeypatch.setattr(LLMClient, "from_env",
                        classmethod(lambda cls, overrides=None: None))


@pytest.fixture(scope="module")
def em():
    return json.loads((ART / "energy_metrics.json").read_text())


@pytest.fixture(scope="module")
def et():
    return C.load_energy_test()


def _window(et, em):
    dw = em["demo_window"]
    start, end, _ = PE.window_bounds(pd.Timestamp(dw["start"]).date(),
                                     pd.Timestamp(dw["end"]).date())
    s = pd.Timestamp(start, tz="UTC")
    e = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    return et[(et["decision_time"] >= s) & (et["decision_time"] < e)].reset_index(drop=True)


def _run_page(mod_name, root):
    import importlib
    import sys
    for p in (root + "/src", root + "/app"):
        if p not in sys.path:
            sys.path.insert(0, p)
    importlib.import_module(mod_name).show()


def _at(query: dict | None = None):
    at = AppTest.from_function(_run_page, kwargs={"mod_name": "page_energy",
                                                  "root": str(ROOT)})
    for k, v in (query or {}).items():
        at.query_params[k] = v
    at.run(timeout=180)
    assert not at.exception, at.exception
    return at


# ---------------------------------------------------------------------------
# Metrics the app and README read
# ---------------------------------------------------------------------------

def test_metrics_report_three_steps_sides_weeks_and_reserve_alert(em):
    steps = [s["step"] for s in em["coverage_steps"]]
    assert steps == ["raw", "static", "adaptive"]
    cov = [s["coverage"] for s in em["coverage_steps"]]
    assert cov[0] < cov[1] < cov[2]
    assert cov[2] == pytest.approx(em["coverage"]["cqr_aci"])
    for k in ("raw", "static", "adaptive"):
        assert {"below", "above"} <= set(em["misses"][k])
        assert {"min", "weeks_below_85pct", "weeks"} <= set(em["weekly_coverage"][k])
    assert em["feedback_delay_h"] == em["horizon_h"] + 2
    ra = em["reserve_alert"]
    for tier in ("watch", "confirmed"):
        for k in ("precision", "recall", "lift", "shortfall_rate_when_not_flagged",
                  "hours", "share_of_hours"):
            assert k in ra["test"][tier], (tier, k)
    assert ra["threshold_watch"] < ra["threshold_confirmed"]
    assert {"flat_hours", "flat_runs"} <= set(em["data_quality"])


def test_adaptive_band_balances_its_misses(em):
    m = em["misses"]["adaptive"]
    assert abs(m["below"] - m["above"]) < 0.01
    assert abs(em["coverage"]["cqr_aci"] - 0.9) <= em["aci_long_run_bound_pp"] / 100


def test_reserve_alert_marks_hours_with_more_shortfalls(et, em):
    """Judged on the event it names: load above committed capacity."""
    short = (et["y"] > et["committed_static"]).to_numpy()
    assert short.mean() == pytest.approx(em["reserve_alert"]["base_rate_test"])
    w = et["risk_watch"].to_numpy(dtype=bool)
    prec, other = short[w].mean(), short[~w].mean()
    assert prec == pytest.approx(em["reserve_alert"]["test"]["watch"]["precision"])
    assert prec > 1.5 * other


def test_reserve_bound_is_the_top_of_the_band(et):
    assert np.allclose(et["upper95"], et["hi"])
    assert np.allclose(et["reserve_dynamic"], np.maximum(et["hi"] - et["mid"], 0))
    assert np.allclose(et["committed_static"], et["mid"] + et["reserve_ref"])


def test_flat_runs_are_flagged(et, em):
    assert et["flat"].sum() == em["data_quality"]["flat_hours"]
    assert list(en.flat_runs(np.array([1, 2, 2, 2, 2, 3, 3, 3, 4.0]))) == \
        [False, True, True, True, True, False, False, False, False]


# ---------------------------------------------------------------------------
# Default replay start
# ---------------------------------------------------------------------------

def test_default_start_reaches_an_alert_before_a_real_shortfall(et, em):
    df = _window(et, em)
    step = PE.default_step(df, em)
    assert 0 < step < len(df)
    assert not df["flat"].iloc[max(0, step - 24): step + 24].any()
    alerts = [a for a in energy_alerts(df, em)
              if a["kind"] == "reserve_shortfall_risk" and a["step"] > step]
    first = alerts[0]["step"]
    ticks = -(-(first - step) // PE._DEFAULT_SPEED)
    assert ticks <= 3, "Play at defaults must show an alert within a few seconds"
    after = df["shortfall_static"].iloc[first + 1: first + 13]
    flat_after = df["flat"].iloc[first + 1: first + 13]
    assert (after[~flat_after] > 0).any(), "the alert should precede a real shortfall"
    assert pd.Timestamp(em["demo_window"]["default_time"]).year in (2019, 2020)


def test_window_cap_admits_at_most_31_days():
    start = pd.Timestamp("2019-01-01").date()
    _, end, capped = PE.window_bounds(start, start + pd.Timedelta(days=31))
    assert capped and (end - start).days + 1 == 31
    _, end, capped = PE.window_bounds(start, start + pd.Timedelta(days=30))
    assert not capped and (end - start).days + 1 == 31


def test_rolling_coverage_is_sent_daily(et):
    d = PE.daily_rollcov(et)
    assert len(d) < len(et) / 20
    assert d["rollcov_aci"].notna().sum() > 500


# ---------------------------------------------------------------------------
# Console behaviour
# ---------------------------------------------------------------------------

def test_console_defaults(et, em):
    at = _at()
    df = _window(et, em)
    assert at.session_state["e_step"] == PE.default_step(df, em)
    assert at.session_state["e_speed"] == 4
    seg = next(w for w in at.button_group if w.key == "e_speed_sel")
    assert seg.label == "Replay speed"


@pytest.mark.parametrize("query, expect", [
    ({"hour": "abc"}, "default"), ({"hour": "3.5"}, 4), ({"hour": "-5"}, 0),
    ({"hour": "1e12"}, "max"), ({"hour": "nan"}, "default"),
    ({"extra": "99"}, "default"), ({"extra": "-3", "hour": "inf"}, "default"),
])
def test_query_params_never_raise_and_clamp(et, em, query, expect):
    at = _at(query)
    df = _window(et, em)
    want = {"default": PE.default_step(df, em), "max": len(df) - 1}.get(expect, expect)
    assert at.session_state["e_step"] == want
    assert 0 <= at.session_state["e_extra"] <= 6
    if query.get("extra") == "99":
        assert at.session_state["e_extra"] == 6
    if query.get("extra") == "-3":
        assert at.session_state["e_extra"] == 0


def test_play_at_last_hour_restarts(et, em):
    at = _at()
    max_step = len(_window(et, em)) - 1
    at.session_state["e_step"] = max_step
    at.run()
    next(b for b in at.button if b.key == "e_play").click().run()
    assert not at.exception
    assert at.session_state["e_playing"]
    assert at.session_state["e_step"] < max_step


def test_play_at_defaults_shows_an_alert_within_a_few_ticks():
    at = _at()
    next(b for b in at.button if b.key == "e_play").click().run()
    for _ in range(3):
        at.run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "ua-feed" in html
    assert "No alerts yet" not in html


def test_frozen_actuals_are_marked_on_the_chart(et):
    i = int(np.flatnonzero(et["flat"].to_numpy())[5])
    df = et.iloc[i - 120: i + 120].reset_index(drop=True)
    fig = PE._main_fig(df, energy_alerts(df, json.loads((ART / "energy_metrics.json").read_text())), 125)
    names = [t.name for t in fig.data]
    assert "Frozen data" in names and "Committed capacity" in names
    frozen = next(t for t in fig.data if t.name == "Frozen data")
    assert len(frozen.x) == int(df["flat"].iloc[:126].sum())
