"""Page 1 — Overview: the idea in one chart, the evidence, how it works."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import common as C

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
        fill="toself", fillcolor=C.BAND_FILL, line={"width": 0},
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


def show() -> None:
    C.page_header(
        "Uncertainty-aware decision agent",
        "An operator assistant that puts a calibrated interval around every "
        "prediction, escalates only when the interval leaves no doubt, and "
        "cites the procedure behind each action it recommends.")

    st.markdown('<p class="ua-kicker">Compressor health on the replay voyage, '
                'hours 300 to 470</p>', unsafe_allow_html=True)
    st.plotly_chart(_hero_fig(), width="stretch", key="o_hero",
                    config=C.CHART_CONFIG)

    mm = C.load_marine_metrics()
    em = C.load_energy_metrics()
    kb = C.load_kb()
    t = mm["targets"]["kMc"]["test"]
    months = len(em["by_month"])
    C.stats([
        (C.pct(t["ua_false_alarm_rate"]),
         "of healthy test points raise a confirmed alert, against "
         f"{C.pct(t['naive_false_alarm_rate'])} for a conventional threshold alarm"),
        (C.pct(t["coverage_adaptive"]),
         "of true values fall inside the stated 90% interval, on held-out "
         "test points the model was not trained on"),
        (C.pct(em["coverage"]["cqr_aci"]),
         f"coverage of the energy band through {months} months of drift; an "
         f"uncalibrated model band delivered {C.pct(em['coverage']['raw_quantile_regression'], 0)}"),
        (f"{kb.n_docs}",
         f"knowledge-base documents ({kb.n_chunks} passages); every recommended "
         "action cites its source"),
    ])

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

    C.note(
        "Field data is messier than these public datasets. The Noise stress test "
        "page pushes sensor noise to eight times normal, lets single transmitters "
        "drift and freezes the grid feeds for six weeks, and measures what still "
        "holds.")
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
            "- **Every number in the app is read from the pipeline artifacts at "
            "runtime;** nothing is hardcoded."
        )
    C.footer()
