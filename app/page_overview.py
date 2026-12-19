"""Page 1 — Overview: the idea in one chart, the evidence, how it works."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import common as C
import stats as S

_EDGE = getattr(C, "BAND_EDGE", {"width": 0})   # band outline, if the theme has one

_HERO = (300, 470)   # voyage hours shown in the hero chart


def _hero_fig() -> go.Figure:
    voy = C.load_marine_voyage()
    thr = C.load_marine_metrics()["thresholds"]["kMc"]
    lo_h, hi_h = _HERO
    w = voy.iloc[lo_h: hi_h + 1]
    x = list(w["step"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x + x[::-1], y=list(w["kMc_hi"]) + list(w["kMc_lo"])[::-1],
        fill="toself", fillcolor=C.BAND_FILL, line=_EDGE,
        hoverinfo="skip", name="90% interval"))
    fig.add_trace(go.Scatter(
        x=x, y=w["kMc_mu"], mode="lines", name="Estimate",
        line={"color": C.BAND, "width": 1.6},
        hovertemplate="%{y:.4f}<extra>estimate</extra>"))
    fig.add_trace(go.Scatter(
        x=x, y=w["kMc"], mode="lines", name="Ground truth (simulator)",
        line={"color": C.INK, "width": 1.4, "dash": "dot"},
        hovertemplate="%{y:.3f}<extra>truth</extra>"))
    naive = [a for a in C.get_naive_alerts()
             if a["kind"].startswith("compressor") and lo_h <= a["step"] <= hi_h]
    ua = [a for a in C.get_marine_alerts()
          if a["kind"].startswith("compressor") and lo_h <= a["step"] <= hi_h]
    fig.add_trace(go.Scatter(
        x=[a["step"] for a in naive], y=[a["estimate"] for a in naive],
        mode="markers", name="Conventional alarm", marker=C.marker_style("alarm", 12),
        hovertemplate="hour %{x}: conventional alarm<extra></extra>"))
    for state, name in (("watch", "Watch"), ("confirmed", "Confirmed")):
        pts = [a for a in ua if a["state"] == state]
        fig.add_trace(go.Scatter(
            x=[a["step"] for a in pts], y=[a["estimate"] for a in pts],
            mode="markers", name=name, marker=C.marker_style(state, 12),
            hovertemplate=f"hour %{{x}}: {name.lower()}<extra></extra>"))
    C.ref_line(fig, thr, f"Action threshold {thr}", position="bottom left")
    false_alarms = [a for a in naive if a["is_false"]]
    if false_alarms:
        a = false_alarms[0]
        fig.add_annotation(
            x=a["step"], y=a["estimate"], ax=-10, ay=62, showarrow=True,
            arrowhead=0, arrowwidth=1, arrowcolor=C.INK3, align="left",
            text=f"{len(false_alarms)} conventional alarms while<br>the compressor is still healthy",
            font={"size": 12.5, "color": C.INK})
    conf = [a for a in ua if a["state"] == "confirmed"]
    if conf:
        a = conf[0]
        fig.add_annotation(
            x=a["step"], y=a["lo"], ax=0, ay=56, showarrow=True,
            arrowhead=0, arrowwidth=1, arrowcolor=C.INK3, align="left",
            text="Confirmed once the whole<br>interval is below the threshold",
            font={"size": 12.5, "color": C.INK})
    watch = [a for a in ua if a["state"] == "watch"]
    if watch:
        a = watch[0]
        fig.add_annotation(
            x=a["step"], y=a["hi"], ax=0, ay=-34, showarrow=True,
            arrowhead=0, arrowwidth=1, arrowcolor=C.INK3, align="left",
            text="Watch: the interval reaches the threshold",
            font={"size": 12.5, "color": C.INK})
    ylo = float(w["kMc_lo"].min()) - 0.006
    yhi = float(w["kMc_hi"].max()) + 0.003
    C.style_fig(fig, 420, top=40)
    fig.update_layout(yaxis_range=[ylo, yhi], xaxis_title="Voyage hour",
                      yaxis_title="Compressor health kMc", hovermode="closest")
    fig.update_yaxes(tickformat=".3f", nticks=5)
    return fig


_NOT_AFFILIATED = ("Independent university research demo on public data. "
                   "Not a Wärtsilä product or service.")


def _marine_link() -> None:
    """Button into the Marine console (same URL path as the page in app.py)."""
    try:
        page = st.Page(lambda: None, title="Marine console", url_path="marine_console")
        st.page_link(page, label="Open the marine console", icon=":material/arrow_forward:")
    except Exception:   # outside st.navigation (tests) a plain link does the job
        st.markdown('<a href="marine_console" target="_self">Open the marine console</a>',
                    unsafe_allow_html=True)


def show() -> None:
    C.page_header(
        "Uncertainty-aware decision agent",
        "An operator assistant that puts a calibrated interval around every "
        "prediction, confirms an alert only when the whole interval is past the "
        "limit, and cites the procedure behind each action it recommends.")
    st.caption(_NOT_AFFILIATED)

    st.markdown('<p class="ua-kicker">Compressor health on the replay voyage, '
                f'hours {_HERO[0]} to {_HERO[1]}</p>', unsafe_allow_html=True)
    st.plotly_chart(_hero_fig(), width="stretch", key="o_hero",
                    config=C.CHART_CONFIG)
    st.caption(
        "The data come from a public gas-turbine simulator. Its compressor "
        "fouling stands in for turbocharger-compressor and charge-air-cooler "
        "fouling on a 4-stroke engine, and its turbine decay for "
        "turbocharger-turbine or nozzle wear. The "
        f"{len(C.load_marine_voyage())}-hour voyage is built by stepping "
        "through the simulator's steady-state operating points.")

    mm = C.load_marine_metrics()
    em = C.load_energy_metrics()
    h = S.marine_headline(mm)
    lo, hi = h["ratio_ci"]
    cov_lo, cov_hi = h["cov_ci"]
    items = [
        (f"~{h['ratio']:.0f}×",
         "fewer false confirmations than a conventional alarm on healthy test "
         f"points: {C.pct(h['ua_rate'])} ({h['ua_k']} of {h['n_healthy']:,}) "
         f"against {C.pct(h['naive_rate'])}. With so few events, the 95% range "
         f"is about {lo:.0f}× to {hi:.0f}×."),
        (C.pct(h["coverage"]),
         f"of true values fall inside the stated {h['target_coverage']:.0%} band "
         f"on held-out test points (95% CI {C.pct(cov_lo)}–{C.pct(cov_hi)}), "
         "in line with the target."),
    ]
    e = S.energy_coverage_steps(em)
    if e["adaptive"] is not None:
        months = len(em.get("by_month", []))
        span = f" over {months} months" if months else ""
        steps = "; ".join(x for x in (
            f"calibrated once {C.pct(e['static'])}" if e["static"] is not None else "",
            f"uncalibrated {C.pct(e['raw'], 0)}" if e["raw"] is not None else "") if x)
        items.append((
            C.pct(e["adaptive"]),
            f"coverage of the energy band{span} of drift. It re-tunes itself to "
            "hold 90% on average" + (f" ({steps})." if steps else ".")))
    ep = mm["targets"]["kMc"]["voyage"]["episodes"]
    w, c, n = ep["ua_watch"], ep["ua_confirmed"], ep["naive"]
    if w["detection_delay_steps"] is not None:
        conf = (f"Confirmed followed after {c['detection_delay_steps']} h, "
                if c["detection_delay_steps"] is not None else "")
        items.append((
            f"{w['detection_delay_steps']} h",
            "from the moment compressor health crossed its limit on the replay "
            f"voyage to the first Watch. {conf}with {c['n_false_raises']} confirmed alerts while "
            f"healthy against {n['n_false_raises']} conventional alarms."))
    C.stats(items)
    _marine_link()

    st.subheader("How it works", anchor=False)
    steps = [
        ("Predict with a stated confidence",
         "Model ensembles estimate equipment health and residual load. Conformal "
         "calibration turns each estimate into an interval whose coverage is "
         "verified on held-out data.",
         "Model ensemble, conformal calibration"),
        ("Escalate on evidence, explain with sources",
         "A watch asks for evidence when the interval reaches the threshold; a "
         "confirmed alert needs the whole interval beyond it. A retrieval agent "
         "explains each alert with cited procedures.",
         "Alert logic, retrieval over the knowledge base"),
        ("Adapt to the operator",
         "An operator-load router shortens advisories under alert pressure and "
         "expands them, with similar past cases, when the operator has time.",
         "Operator-load router, three advisory modes"),
    ]
    st.markdown(
        '<div class="ua-steps">' + "".join(
            f'<div class="ua-step"><div class="ua-step-n">{i}</div>'
            f'<div class="ua-step-t">{t_}</div><div class="ua-step-b">{b}</div>'
            f'<div class="ua-step-p">{p}</div></div>'
            for i, (t_, b, p) in enumerate(steps, 1)) + "</div>",
        unsafe_allow_html=True)

    nm = C.load_noise_metrics()
    C.note(
        "Field data is messier than these public datasets. The Noise stress test "
        f"page pushes sensor noise to {max(nm['marine']['levels']):g} times normal, "
        "lets single transmitters drift and freezes the grid feeds for "
        f"{nm['energy']['fault']['weeks']} weeks, and measures what still holds.")
    with st.expander("What is real in this demo"):
        n = mm["n"]
        noise = ", ".join(f"{k} {v:.1%}" for k, v in list(mm["noise_rel"].items())[:5])
        st.markdown(
            f"- **Marine data:** the public UCI naval propulsion simulator; "
            f"{n['train']:,} training rows, {n['test']:,} held-out test rows and a "
            f"{n['voyage']}-hour replay voyage on operating points never used in "
            f"training. Instrument-class sensor noise is injected ({noise}, …); "
            "the Noise stress test page shows what happens when it grows.\n"
            f"- **Energy data:** Open Power System Data for Finland, "
            f"{em['n']['test']:,} hourly test rows of {em['horizon_h']:g}-hour-ahead "
            "residual-load forecasts.\n"
            "- **Knowledge base:** synthetic documents written from general "
            "engineering practice, not manufacturer documentation.\n"
            "- **Advisories:** a deterministic extractive composer by default; an "
            "optional LLM endpoint is used only when configured and always falls "
            "back offline.\n"
            "- **Numbers:** the headline figures on these pages are read from "
            "the pipeline artifacts when the page loads, not typed in."
        )
    C.footer()
