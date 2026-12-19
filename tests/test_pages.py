"""Explanatory pages: statistics helpers and what the pages show."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import stats as S
from uaagent.agent import LLMClient

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


@pytest.fixture(autouse=True)
def _no_real_llm(monkeypatch):
    monkeypatch.setattr(LLMClient, "from_env",
                        classmethod(lambda cls, overrides=None: None))


@pytest.fixture(scope="module")
def mm():
    return json.loads((ART / "marine_metrics.json").read_text())


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def test_wilson_matches_known_values():
    lo, hi = S.wilson(3, 1133)
    assert lo == pytest.approx(0.0009, abs=5e-5)
    assert hi == pytest.approx(0.0078, abs=5e-5)
    lo, hi = S.wilson(2034, 2292)
    assert (round(lo, 3), round(hi, 3)) == (0.874, 0.900)


def test_wilson_edges_stay_in_unit_interval():
    assert S.wilson(0, 50)[0] == 0.0
    assert S.wilson(50, 50)[1] == 1.0
    assert all(np.isnan(S.wilson(0, 0)))


def test_ratio_ci_katz():
    r, lo, hi = S.ratio_ci(57, 1133, 3, 1133)
    assert r == pytest.approx(19.0)
    assert lo == pytest.approx(5.97, abs=0.01)
    assert hi == pytest.approx(60.5, abs=0.1)
    assert all(np.isnan(S.ratio_ci(5, 10, 0, 10)))


def test_precision_at_prevalence():
    # kMc: conventional 97.2% / 5.0%, confirmed 85.1% / 0.26% (audit: 50% vs 94%)
    assert S.precision_at(0.05, 0.9724, 0.0503) == pytest.approx(0.504, abs=0.002)
    assert S.precision_at(0.05, 0.8507, 0.00265) == pytest.approx(0.944, abs=0.002)
    assert np.isnan(S.precision_at(0.05, 0.0, 0.0))


def test_rising_edges_and_rule_of_three():
    assert S.rising_edges([1, 1, 0, 1, 0, 0, 1]).tolist() == [
        True, False, False, True, False, False, True]
    assert S.rule_of_three(564) * 1000 == pytest.approx(5.32, abs=0.01)


def test_marine_headline_recomputes_metrics(mm):
    h = S.marine_headline(mm)
    s = mm["targets"]["kMc"]["test"]
    assert h["ua_rate"] == pytest.approx(s["ua_false_alarm_rate"])
    assert h["naive_rate"] == pytest.approx(s["naive_false_alarm_rate"])
    assert h["coverage"] == pytest.approx(s["coverage_adaptive"])
    assert h["cov_ci"][0] < h["coverage"] < h["cov_ci"][1]
    assert h["ratio_ci"][0] < h["ratio"] < h["ratio_ci"][1]


def test_matched_threshold_has_the_same_false_alarm_rate(mm):
    test = pd.read_csv(ART / "marine_test.csv")
    for t in ("kMc", "kMt"):
        r = S.matched_comparison(test, t, mm["thresholds"][t])
        s = mm["targets"][t]["test"]
        assert r["moved"]["false_alarm"] == pytest.approx(r["confirmed"]["false_alarm"])
        assert r["confirmed"]["detection"] == pytest.approx(
            s["ua_confirmed_rate_when_degraded"])
        assert r["conventional"]["false_alarm"] == pytest.approx(
            s["naive_false_alarm_rate"])
        assert r["shift"] > 0
        # same discrimination: a moved threshold detects at least about as much
        assert r["moved"]["detection"] >= r["confirmed"]["detection"] - 0.01


def test_alert_burden_counts_match_the_episode_summary(mm):
    voy = pd.read_csv(ART / "marine_voyage.csv")
    for t in ("kMc", "kMt"):
        b = S.alert_burden(voy, t, mm["thresholds"][t])
        ep = mm["targets"][t]["voyage"]["episodes"]
        assert b["healthy_hours"] == mm["targets"][t]["voyage"]["n_healthy"]
        for k, key in (("conventional", "naive"), ("watch", "ua_watch"),
                       ("confirmed", "ua_confirmed")):
            assert b[k]["n"] == ep[key]["n_false_raises"]
            assert b[k]["n_raw"] >= b[k]["n"]


def test_wash_hour_is_read_from_the_voyage():
    voy = pd.read_csv(ART / "marine_voyage.csv")
    assert S.wash_hour(voy) == int(voy.loc[voy["wash"].astype(bool), "step"].iloc[0])
    assert S.wash_hour(voy.drop(columns="wash")) is None


@pytest.mark.parametrize("cov, expected", [
    ({"raw_quantile_regression": 0.77, "cqr_static": 0.86, "cqr_aci": 0.90},
     {"raw": 0.77, "static": 0.86, "adaptive": 0.90}),
    ({"raw": 0.7, "static": 0.8, "aci_asym": 0.9},
     {"raw": 0.7, "static": 0.8, "adaptive": 0.9}),
    ({}, {"raw": None, "static": None, "adaptive": None}),
])
def test_energy_coverage_steps_reads_old_and_new_keys(cov, expected):
    assert S.energy_coverage_steps({"coverage": cov}) == expected
    assert S.energy_coverage_steps({}) == {"raw": None, "static": None, "adaptive": None}


def test_recalibrated_only_band_rebuilds_the_saved_coverage():
    """The voyage trace for 'Recalibrated only' is rebuilt from the
    not-recalibrated band; its coverage must match the pipeline's."""
    import page_noise

    nm = json.loads((ART / "noise_metrics.json").read_text())
    tm = nm["marine"]["targets"]["kMc"]
    traces = pd.read_csv(ART / "noise_marine_voyage.csv")
    truth = pd.read_csv(ART / "marine_voyage.csv")["kMc"].to_numpy()
    for row in tm["voyage"]["recal"]:
        tr = traces[traces["level"] == row["level"]].sort_values("step")
        _, lo, hi = page_noise._scenario_band(tr, "recal", tm["test"], row["level"])
        cov = float(np.mean((truth >= lo) & (truth <= hi)))
        assert cov == pytest.approx(row["coverage"], abs=1e-9)


# ---------------------------------------------------------------------------
# Pages render and show the new content
# ---------------------------------------------------------------------------

def _run_page(mod_name, root):
    # Self-contained: AppTest.from_function extracts this function's source.
    import sys
    import importlib
    for p in (root + "/src", root + "/app"):
        if p not in sys.path:
            sys.path.insert(0, p)
    importlib.import_module(mod_name).show()


def _text(at) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [h.value for h in at.subheader] + [t.label for t in at.tabs]
    return "\n".join(parts)


@pytest.mark.parametrize("page, must_show", [
    ("page_overview", ["fewer false confirmations", "95% range",
                       "Not a Wärtsilä product", "turbocharger", "in line with the target"]),
    ("page_trust", ["Isn't this just a lower threshold?", "Speed-adaptive",
                    "threshold moved to match", "Per 1,000 healthy hours",
                    "average over many cases", "95% CI"]),
    ("page_noise", ["Noisier sensors", "A drifting sensor", "Frozen grid feeds",
                    "expected by construction", "dry-dock", "values that stop changing"]),
    ("page_pilot", ["Shadow-mode trial and simulator validation", "Aboa Mare",
                    "Months 1–6", "work orders", "first-refusal",
                    "balance-responsible party", "Not a Wärtsilä product"]),
])
def test_page_shows_new_content(page, must_show):
    at = AppTest.from_function(_run_page, kwargs={"mod_name": page, "root": str(ROOT)})
    at.run(timeout=180)
    assert not at.exception, f"{page}: {at.exception}"
    text = _text(at)
    for s in must_show:
        assert s in text, f"{page}: missing {s!r}"
    for s in ("leaves no doubt", "survives drift", "nothing is hardcoded",
              "signal to monitor in service"):
        assert s not in text, f"{page}: still says {s!r}"


def test_noise_calibration_control_cannot_be_emptied():
    at = AppTest.from_function(_run_page, kwargs={"mod_name": "page_noise",
                                                  "root": str(ROOT)})
    at.run(timeout=180)
    ctl = next(w for w in at.button_group if w.key == "n_scen")
    assert {getattr(o, "content", o) for o in ctl.options} >= {"Retrained + recalibrated", "Recalibrated only",
                                "Not recalibrated"}
    _choose(ctl, "recal", "Recalibrated only").run()
    assert not at.exception, at.exception
    assert at.session_state["n_scen"] == "recal"
    next(w for w in at.button_group if w.key == "n_scen").set_value(None).run()
    assert not at.exception, at.exception
    assert at.session_state["n_scen"] == "recal"


def test_energy_coverage_steps_prefers_the_explicit_steps():
    em = {"coverage": {"cqr_aci": 0.5},
          "coverage_steps": [{"step": "raw", "coverage": 0.77},
                             {"step": "static", "coverage": 0.86},
                             {"step": "adaptive", "coverage": 0.90}]}
    assert S.energy_coverage_steps(em) == {"raw": 0.77, "static": 0.86, "adaptive": 0.90}


def _choose(widget, key, label):
    """Select an option: newer Streamlit test harnesses take the shown label."""
    opts = list(widget.options)
    return widget.set_value(label if label in opts else key)
