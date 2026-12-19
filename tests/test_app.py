"""Smoke and behaviour tests for the app pages and the shared UI layer."""
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

import common
from uaagent import agent as agent_mod
from uaagent.agent import LLMClient

ROOT = Path(__file__).resolve().parents[1]

# chat() calls made by the fake LLM clients below (same process as AppTest)
CALLS: list[str] = []


@pytest.fixture(autouse=True)
def _no_real_llm(monkeypatch):
    """App tests must never reach a real endpoint or the user's token file
    (a real ~/.aitta_token may exist on a developer machine)."""
    monkeypatch.setattr(
        LLMClient, "from_env",
        classmethod(lambda cls, overrides=None: None))
    reset = getattr(agent_mod, "reset_llm_guards", None)
    if reset:
        reset()
    common.explain_cached.clear()
    CALLS.clear()
    yield
    if reset:
        reset()


def _run_page(mod_name, root):
    # AppTest.from_function extracts this function's source into a temp
    # script, so it must be self-contained: all imports inside the body.
    import sys
    import importlib
    for p in (root + "/src", root + "/app"):
        if p not in sys.path:
            sys.path.insert(0, p)
    importlib.import_module(mod_name).show()


def _run_advisory(root, allow_llm=True):
    # Self-contained: AppTest.from_function extracts this function's source.
    import sys
    for p in (root + "/src", root + "/app"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import common as C

    alert = {
        "id": "A-test", "domain": "marine", "kind": "compressor_decay",
        "state": "confirmed", "t": "h050", "step": 50,
        "estimate": 0.968, "lo": 0.962, "hi": 0.971, "threshold": 0.975,
        "coverage": 0.9, "unit": "",
        "context": {"speed_knots": 18.0, "fuel_flow_kg_s": 1.31,
                    "T2_C": 585.0, "P2_bar": 8.9},
    }
    C.render_advisory(alert, "focus", allow_llm=allow_llm, key="t")


@pytest.mark.parametrize("page", [
    "page_overview", "page_marine", "page_energy", "page_trust", "page_noise",
    "page_pilot",
])
def test_page_renders(page):
    at = AppTest.from_function(
        _run_page, kwargs={"mod_name": page, "root": str(ROOT)})
    at.run(timeout=180)
    assert not at.exception, f"{page}: {at.exception}"


def test_full_app_runs_with_glossary():
    """The real entry point (st.navigation) renders its default page and
    the glossary popover that every page shares.

    at.switch_page only supports file-based pages/* multipage apps, not
    st.Page(function) navigation, so the other pages are covered by the
    per-page wrapper tests above.
    """
    at = AppTest.from_file(str(ROOT / "app" / "app.py"))
    at.run(timeout=180)
    assert not at.exception, at.exception
    gloss = " ".join(m.value for m in at.markdown if "ua-gloss" in m.value)
    for term in ("kMc", "90% interval", "Coverage", "CQR", "ACI",
                 "Residual load", "Committed capacity", "Watch", "Confirmed"):
        assert term in gloss, term


def test_app_pages_have_explicit_url_paths():
    import ast
    tree = ast.parse((ROOT / "app" / "app.py").read_text(encoding="utf-8"))
    paths = [k.value.value for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "Page"
             for k in n.keywords if k.arg == "url_path"]
    assert paths == ["overview", "marine_console", "energy_console",
                     "trust_validation", "stress_test", "pilot_proposal"]


class _TimeoutLLM(LLMClient):
    def chat(self, messages, timeout=None, **kw):
        CALLS.append("chat")
        raise requests.Timeout("simulated connect timeout")


def _fake_client():
    return _TimeoutLLM("https://aitta-api.csc.fi/openai/v1",
                       "dummy-token", "openai/gpt-oss-120b")


def test_advisory_is_offline_until_ask_llm_is_clicked(monkeypatch):
    """With a configured LLM the deterministic advisory shows at once; the
    model is asked only after "Ask LLM". A failed call warns with a safe
    reason and the provenance line names the deterministic composer."""
    monkeypatch.setattr(common, "get_llm_client", _fake_client)
    at = AppTest.from_function(_run_advisory, kwargs={"root": str(ROOT)})
    at.run(timeout=180)
    assert not at.exception, at.exception
    assert CALLS == []
    assert not at.warning
    captions = [c.value for c in at.caption]
    assert any("Text: deterministic composer" in c
               and "Numbers: computed, not generated" in c
               and "Advisory only" in c for c in captions)
    ask = [b for b in at.button if b.label == "Ask LLM"]
    assert len(ask) == 1

    ask[0].click().run(timeout=180)
    assert not at.exception, at.exception
    assert CALLS, "the LLM is asked after the click"
    warnings = [w.value for w in at.warning]
    assert any("unavailable" in w and "timeout" in w for w in warnings)
    assert not any("simulated" in w or "dummy-token" in w for w in warnings)
    assert any("Text: deterministic composer" in c.value for c in at.caption)
    assert not [b for b in at.button if b.label == "Ask LLM"]


def test_advisory_never_offers_llm_during_playback(monkeypatch):
    monkeypatch.setattr(common, "get_llm_client", _fake_client)
    at = AppTest.from_function(
        _run_advisory, kwargs={"root": str(ROOT), "allow_llm": False})
    at.run(timeout=180)
    assert not at.exception, at.exception
    assert not [b for b in at.button if b.label == "Ask LLM"]
    assert CALLS == []


def test_advisory_focus_keeps_tier_interval_and_response():
    at = AppTest.from_function(_run_advisory, kwargs={"root": str(ROOT)})
    at.run(timeout=180)
    assert not at.exception, at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "ua-tier" in html and "Confirmed." in html
    assert "Plan a compressor wash" in html
    assert "ua-confidence" in html and "9 of 10" in html


@pytest.mark.parametrize("raw, bad", [
    ("See [the manual](https://evil.example/x?h=1)", "evil.example"),
    ("![x](https://evil.example/p.png?alert=1) wash", "evil.example"),
    ("Visit https://evil.example now", "evil.example"),
    ("<https://evil.example>", "evil.example"),
    ("data:image/png;base64,AAAA", "data:"),
    ("line one\n\nline two [ref]\n\n[ref]: https://evil.example", "evil"),
])
def test_plain_text_strips_links_and_images(raw, bad):
    out = common.plain_text(raw)
    assert bad not in out
    assert "\n" not in out
    assert "<" not in common.safe_html("<b>x</b>")


def test_plain_text_keeps_link_text():
    assert common.plain_text("Check [the gauges](http://x.y) first") == \
        "Check the gauges first"


def test_text_provenance_labels():
    class Ex:
        generator = "offline-extractive"
    assert common.text_provenance(Ex()) == "Text: deterministic composer"
    Ex.generator = "llm:openai/gpt-oss-120b"
    assert common.text_provenance(Ex()) == "Text: LLM (openai/gpt-oss-120b)"
    Ex.text_source = "deterministic composer"
    assert common.text_provenance(Ex()) == "Text: deterministic composer"


def test_tier_responses_and_health_label():
    a = {"domain": "marine", "kind": "compressor_decay", "state": "watch",
         "estimate": 0.9808, "lo": 0.9732, "hi": 0.9884, "threshold": 0.975,
         "unit": "", "step": 287,
         "context": {"interval_width": 0.0152, "typical_width": 0.0072}}
    assert common.low_speed_watch(a)
    assert common.tier_response(a).startswith("Hard to judge at this speed")
    a["context"]["interval_width"] = 0.0072
    assert not common.low_speed_watch(a)
    assert common.tier_response(a).startswith("Keep an eye on it")
    a["state"] = "confirmed"
    assert "wash" in common.tier_response(a)
    label = common.ua_alert_label(a)
    assert "Compressor health 0.981 (1 = as new)" in label
    assert "Confirmed" in label and "decay" not in label


def test_route_mode_hysteresis():
    rm = common.route_mode
    # escalation is immediate
    assert rm(0.7, "focus", "standard", 0) == "focus"
    # stepping down waits for the minimum dwell ...
    assert rm(0.1, "deep_dive", "focus", 3) == "focus"
    # ... and for the load to clear the deadband below the entry threshold
    assert rm(0.55, "standard", "focus", 48) == "focus"
    assert rm(0.45, "standard", "focus", 48) == "standard"
    assert rm(0.2, "deep_dive", "standard", 48) == "standard"
    assert rm(0.1, "deep_dive", "standard", 48) == "deep_dive"
    assert rm(0.3, "standard", None, 0) == "standard"


def test_noise_page_controls_update_the_readouts():
    """Noise level and calibration controls re-render the marine readouts."""
    import json

    nm = json.loads((ROOT / "artifacts" / "noise_metrics.json").read_text())
    stale8 = next(r for r in nm["marine"]["targets"]["kMc"]["test"]["stale"]
                  if r["level"] == 8.0)
    expected = f"{stale8['coverage'] * 100:.1f}%"

    at = AppTest.from_function(
        _run_page, kwargs={"mod_name": "page_noise", "root": str(ROOT)})
    at.run(timeout=180)
    assert not at.exception, at.exception
    next(w for w in at.select_slider if w.key == "n_level").set_value(8.0).run()
    _choose(next(w for w in at.button_group if w.key == "n_scen"),
            "stale", "Not recalibrated").run()
    assert not at.exception, at.exception
    assert at.session_state["n_level"] == 8.0
    assert at.session_state["n_scen"] == "stale"
    assert any(expected in m.value and "Interval coverage" in m.value
               for m in at.markdown)


def _choose(widget, key, label):
    """Select an option: newer Streamlit test harnesses take the shown label."""
    opts = list(widget.options)
    return widget.set_value(label if label in opts else key)
