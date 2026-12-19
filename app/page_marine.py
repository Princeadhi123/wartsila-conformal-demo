"""Page 2 — Marine console: live replay of the voyage with UA alerts."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import common as C

_TARGETS = {"kMc": "Compressor kMc", "kMt": "HP turbine kMt"}
_SENSORS = {"T48": "HP turbine exit temperature T48, °C",
            "T2": "Compressor outlet temperature T2, °C",
            "P2": "Compressor outlet pressure P2, bar",
            "mf": "Fuel flow, kg/s"}
_YRANGES = {"kMc": [0.955, 1.005], "kMt": [0.972, 1.004]}
_WINDOW = 240
_WASH_STEP = 560
_TRANSPARENT = "rgba(0,0,0,0)"
_CONVENTIONAL_ALARM = "Conventional alarm"
_MODES = {"Auto": "Auto", "Focus": "focus", "Standard": "standard",
          "Deep dive": "deep_dive"}
_RANK = {"band": 1, "est": 2, "truth": 3, "alarm": 4, "watch": 5, "confirmed": 6}


def _state_at(row, target: str) -> str:
    if row[f"{target}_confirmed_state"]:
        return "confirmed"
    if row[f"{target}_watch_state"]:
        return "watch"
    return "normal"


def _spark(title: str, x, y, height: int = 128) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="lines", line={"color": C.INK2, "width": 1.3},
        hovertemplate="hour %{x}: %{y:,.2f}<extra></extra>"))
    C.style_fig(fig, height, legend=False, top=26, hovermode="x")
    fig.update_layout(
        title={"text": title, "font": {"size": 12, "color": C.INK2},
               "x": 0, "xanchor": "left", "y": 0.98, "yanchor": "top"},
        uirevision=title,
    )
    fig.update_xaxes(showticklabels=False, showline=False)
    fig.update_yaxes(nticks=3, tickformat="~s")
    return fig


def _add_alert_markers(fig: go.Figure, ua: list[dict], naive: list[dict],
                       target: str, row: int, xset: set,
                       legend_done: set) -> None:
    kind_prefix = "compressor" if target == "kMc" else "turbine"
    for state, lname in (("watch", "Watch"), ("confirmed", "Confirmed")):
        pts = [a for a in ua if a["kind"].startswith(kind_prefix)
               and a["state"] == state and a["step"] in xset]
        if pts:
            fig.add_trace(
                go.Scatter(
                    x=[a["step"] for a in pts],
                    y=[a["estimate"] for a in pts], mode="markers",
                    marker=C.marker_style(state, 12),
                    name=lname, legendgroup=lname, legendrank=_RANK[state],
                    showlegend=lname not in legend_done,
                    hovertemplate=f"hour %{{x}}: {lname.lower()}<extra></extra>"),
                row=row, col=1)
            legend_done.add(lname)
    pts = [a for a in naive if a["kind"].startswith(kind_prefix)
           and a["step"] in xset]
    if pts:
        fig.add_trace(
            go.Scatter(
                x=[a["step"] for a in pts],
                y=[a["estimate"] for a in pts], mode="markers",
                marker=C.marker_style("alarm", 12),
                name=_CONVENTIONAL_ALARM, legendgroup="naive",
                legendrank=_RANK["alarm"], showlegend="naive" not in legend_done,
                hovertemplate="hour %{x}: conventional alarm<extra></extra>"),
            row=row, col=1)
        legend_done.add("naive")


def _main_fig(win: pd.DataFrame, ua: list[dict], naive: list[dict],
              truth: bool, wash_step: int | None,
              thresholds: dict) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.07)
    x = list(win["step"])
    xset = set(x)
    legend_done = set()
    for i, target in enumerate(_TARGETS, start=1):
        fig.add_trace(
            go.Scatter(
                x=x + x[::-1],
                y=list(win[f"{target}_hi"]) + list(win[f"{target}_lo"])[::-1],
                fill="toself", fillcolor=C.BAND_FILL,
                line={"width": 0}, hoverinfo="skip",
                name="90% interval", legendgroup="band", legendrank=_RANK["band"],
                showlegend="band" not in legend_done),
            row=i, col=1)
        legend_done.add("band")
        fig.add_trace(
            go.Scatter(x=x, y=win[f"{target}_mu"], mode="lines",
                       line={"color": C.BAND, "width": 1.4},
                       name="Estimate", legendgroup="est", legendrank=_RANK["est"],
                       showlegend="est" not in legend_done,
                       hovertemplate="%{y:.4f}<extra>" + target + "</extra>"),
            row=i, col=1)
        legend_done.add("est")
        if truth:
            fig.add_trace(
                go.Scatter(x=x, y=win[target], mode="lines",
                           line={"color": C.INK, "width": 1.4, "dash": "dot"},
                           name="Ground truth (simulator)",
                           legendgroup="truth", legendrank=_RANK["truth"],
                           showlegend="truth" not in legend_done,
                           hovertemplate="%{y:.3f}<extra>truth</extra>"),
                row=i, col=1)
            legend_done.add("truth")
        C.ref_line(fig, thresholds[target], f"Threshold {thresholds[target]}",
                   row=i, col=1, position="bottom left")
        _add_alert_markers(fig, ua, naive, target, i, xset, legend_done)
    if wash_step is not None:
        for i in (1, 2):
            fig.add_vline(x=wash_step, line={"color": C.INK3, "width": 1,
                                             "dash": "dot"}, row=i, col=1)
        fig.add_annotation(x=wash_step, y=1.0, yref="y domain", yanchor="bottom",
                           text="Compressor wash", showarrow=False,
                           font={"size": 12, "color": C.INK2}, xanchor="left",
                           xshift=4)
    # legend swatches for marker types not in view yet, so the legend never
    # changes during playback (a [None] point keeps the legend entry)
    for lname, kind in ((_CONVENTIONAL_ALARM, "alarm"), ("Watch", "watch"),
                        ("Confirmed", "confirmed")):
        done_key = "naive" if kind == "alarm" else lname
        if done_key not in legend_done:
            fig.add_trace(
                go.Scatter(x=[None], y=[None], mode="markers",
                           marker=C.marker_style(kind, 12), hoverinfo="skip",
                           name=lname, legendrank=_RANK[kind], showlegend=True),
                row=1, col=1)
    C.style_fig(fig, 520, top=36)
    fig.update_layout(uirevision="marine-main", hovermode="x")
    for i, target in enumerate(_TARGETS, start=1):
        fig.update_yaxes(range=_YRANGES[target], title_text=_TARGETS[target],
                         tickformat=".3f", nticks=5, row=i, col=1)
    fig.update_xaxes(title_text="Voyage hour", row=2, col=1)
    return fig


def _live(voy, metrics, ua, naive, fuel_price, mode_override, extra):
    if st.session_state.get("m_dirty"):
        st.rerun()
    ss = st.session_state
    max_step = len(voy) - 1
    if ss.m_playing:
        ss.m_step = min(ss.m_step + ss.m_speed, max_step)
        if ss.m_step >= max_step:
            ss.m_playing = False
            st.rerun()
    step = int(ss.m_step)
    row = voy.iloc[step]

    states = {t: _state_at(row, t) for t in _TARGETS}
    active = sum(s != "normal" for s in states.values()) + extra
    new = sum(1 for a in ua if step - 24 < a["step"] <= step)
    crit = any(s == "confirmed" for s in states.values())
    score, mode = C.operator_load(active, new, crit)
    if mode_override != "Auto":
        mode = mode_override

    # ---- status strip ------------------------------------------------------
    fep = row["fuel_excess_pct"]
    pen = ("–" if pd.isna(fep) else
           f"€{float(fep) / 100 * float(row['mf_healthy']) * 3600 * 24 / 1000 * fuel_price:,.0f}"
           "<small> /day</small>")
    load_tip = (f"{active} active alerts, {new} new in the last 24 h, "
                f"{'a' if crit else 'no'} confirmed alert")
    with st.container(key="m_replay_status"):
        st.markdown(C.readouts([
            ("Voyage hour", f"{step}"),
            ("Ship speed", f"{row['v']:.0f}<small> kn</small>"),
            ("Compressor", C.state_html(states["kMc"])),
            ("Turbine", C.state_html(states["kMt"])),
            ("Operator load", f"{score:.2f}", load_tip),
            ("Advisory mode", C.MODE_LABEL[mode], C.MODE_DESCRIPTIONS[mode]),
            ("Fuel penalty, illustrative", pen,
             "Extra fuel of the true decay state at this speed and fuel price"),
        ]), unsafe_allow_html=True)

    left, right = st.columns([0.65, 0.35], gap="medium")
    with left:
        win = (voy.iloc[: step + 1] if ss.m_full
               else voy.iloc[max(0, step - _WINDOW + 1): step + 1])
        wash_step = _WASH_STEP if step >= _WASH_STEP else None
        st.plotly_chart(
            _main_fig(win, ua, naive, ss.m_truth, wash_step,
                      metrics["thresholds"]),
            width="stretch", key="m_main_chart",
            config={"scrollZoom": False, "displayModeBar": False},
        )
        st.caption(
            "The interval widens at low ship speed, where the plant's health "
            "is harder to observe."
        )
        cols = st.columns(4)
        for col, (sensor, label) in zip(cols, _SENSORS.items()):
            col.plotly_chart(_spark(label, win["step"], win[sensor]),
                             width="stretch",
                             key=f"m_spark_{sensor}",
                             config={"scrollZoom": False, "displayModeBar": False})
    with right, st.container(height=760):
        st.markdown('<div class="ua-panel-h">Conventional alarms</div>'
                    '<p class="ua-panel-s">Fire when the point estimate is below '
                    'the threshold.</p>', unsafe_allow_html=True)
        C.render_naive_feed(naive, step, ss.m_truth, max_items=4)
        st.markdown('<div class="ua-panel-h">Uncertainty-aware agent</div>'
                    '<p class="ua-panel-s">Watch when the interval reaches the '
                    'threshold; confirmed when all of it is past.</p>',
                    unsafe_allow_html=True)
        sel = C.render_ua_feed(ua, step, "m_alert_sel", max_items=5)
        st.markdown(f'<div class="ua-panel-h ua-sep">Advisory</div><p class="ua-panel-s">'
                    f'{C.MODE_LABEL[mode]} mode. {C.MODE_DESCRIPTIONS[mode]}</p>',
                    unsafe_allow_html=True)
        if sel is None:
            st.caption("The advisory appears once the agent raises an alert.")
        else:
            C.render_advisory(sel, mode)


def _mark_dirty() -> None:
    st.session_state.m_dirty = True


def _play_pause() -> None:
    ss = st.session_state
    ss.m_playing = not ss.m_playing
    ss.m_dirty = True


def _restart() -> None:
    ss = st.session_state
    ss.m_step, ss.m_playing = 0, False
    ss.m_dirty = True


def _jump(step) -> None:
    ss = st.session_state
    ss.m_step = step
    ss.m_dirty = True


def _on_speed() -> None:
    ss = st.session_state
    if ss.m_speed_sel is not None:
        ss.m_speed = ss.m_speed_sel
    ss.m_dirty = True


def _on_truth() -> None:
    ss = st.session_state
    ss.m_truth = ss.m_truth_t
    ss.m_dirty = True


def _on_full() -> None:
    ss = st.session_state
    ss.m_full = ss.m_full_t
    ss.m_dirty = True


def _on_slider() -> None:
    ss = st.session_state
    ss.m_step = ss.m_slider
    ss.m_dirty = True


def show() -> None:
    C.reserve_replay_status_space()
    C.reserve_chart_space({
        "m_main_chart": 520, "m_spark_T48": 128, "m_spark_T2": 128,
        "m_spark_P2": 128, "m_spark_mf": 128})
    C.page_header(
        "Marine console",
        "A frigate's gas-turbine plant replays 720 operating hours. The agent "
        "estimates compressor and turbine decay with a calibrated 90% interval "
        "and confirms an alert only when the whole interval is past the action "
        "threshold.")
    voy = C.load_marine_voyage()
    metrics = C.load_marine_metrics()
    ua = C.get_marine_alerts()
    naive = C.get_naive_alerts()

    ss = st.session_state
    ss.setdefault("m_step", 380)
    ss.setdefault("m_playing", False)
    ss.setdefault("m_speed", 4)
    ss.setdefault("m_truth", False)
    ss.setdefault("m_full", False)
    ss.setdefault("m_extra", 0)
    ss.setdefault("m_dirty", False)
    if not ss.get("m_qp_done"):
        ss.m_qp_done = True
        qp = st.query_params
        if qp.get("hour"):
            ss.m_step = max(0, min(len(voy) - 1, int(qp["hour"])))
        if qp.get("truth") == "1":
            ss.m_truth = True
        if qp.get("extra"):
            ss.m_extra = int(qp["extra"])

    bar = st.container(horizontal=True, vertical_alignment="center",
                       gap="small", key="m_transport")
    with bar:
        st.button("Pause" if ss.m_playing else "Play",
                  icon=":material/pause:" if ss.m_playing else ":material/play_arrow:",
                  key="m_play", type="primary", on_click=_play_pause)
        st.button("Restart", icon=":material/replay:", key="m_restart",
                  on_click=_restart)
        st.button("First alert", key="m_first", on_click=_jump,
                  args=(min(a["step"] for a in ua),),
                  help="Jump to the hour of the first uncertainty-aware alert")
        st.button("Wash", key="m_wash", on_click=_jump, args=(_WASH_STEP,),
                  help="Jump to the compressor wash at hour 560")
        ss.m_step = max(0, min(int(ss.m_step), len(voy) - 1))
        ss.m_slider = int(ss.m_step)
        st.slider("Voyage hour", 0, len(voy) - 1,
                  key="m_slider", on_change=_on_slider,
                  label_visibility="collapsed")
        ss.m_speed_sel = ss.m_speed
        st.segmented_control("Hours per tick", [1, 4, 12],
                             format_func=lambda v: f"{v} h", key="m_speed_sel",
                             on_change=_on_speed, label_visibility="collapsed",
                             help="Voyage hours advanced per second of playback")
        ss.m_truth_t = ss.m_truth
        st.toggle("Ground truth", key="m_truth_t", on_change=_on_truth,
                  help="Reveal the simulator's true decay; marks false alarms")
        with st.popover("Settings", icon=":material/tune:"):
            mode_label = st.selectbox(
                "Advisory mode", list(_MODES), key="m_mode", on_change=_mark_dirty,
                help="Auto follows the operator-load router")
            extra = st.slider(
                "Concurrent alerts from other assets", 0, 6, key="m_extra",
                on_change=_mark_dirty,
                help="Simulated alert pressure; raises the operator load")
            fuel_price = st.number_input(
                "Fuel price, EUR per tonne (illustrative)", 100, 2000, 700, 50,
                key="m_fuel_price", on_change=_mark_dirty)
            ss.m_full_t = ss.m_full
            st.toggle("Show the full voyage history", key="m_full_t",
                      on_change=_on_full)
    mode_override = _MODES.get(mode_label, "Auto")

    ss.m_dirty = False
    st.fragment(run_every=1.0 if ss.m_playing else None)(_live)(
        voy, metrics, ua, naive, fuel_price, mode_override, extra)
    C.footer()
