"""Page 3 — Energy console: residual-load forecasting replay."""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as C
from uaagent.marine import episodes

_MAX_WINDOW_DAYS = 31
_TRAIL_H = 96
_PLOT_LEFT = 66  # shared left margin so the two replay charts align in time
_MODES = {"Auto": "Auto", "Focus": "focus", "Standard": "standard",
          "Deep dive": "deep_dive"}


def _time_axes(fig: go.Figure, xlo, xhi) -> None:
    fig.update_xaxes(range=[xlo, xhi], tickformat="%d %b<br>%H:%M",
                     hoverformat="%d %b %H:%M UTC")
    fig.update_yaxes(tickformat=",.0f", automargin=False)


def _main_fig(df: pd.DataFrame, alerts: list[dict], step: int) -> go.Figure:
    lo_i = max(0, step - _TRAIL_H + 1)
    shown = df.iloc[lo_i: step + 1]
    fc = df.iloc[lo_i: min(step + 2, len(df))]  # + next forecast horizon
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(fc["target_time"]) + list(fc["target_time"])[::-1],
        y=list(fc["hi"]) + list(fc["lo"])[::-1],
        fill="toself", fillcolor=C.BAND_FILL, line={"width": 0},
        hoverinfo="skip", name="90% interval", legendrank=3))
    fig.add_trace(go.Scatter(
        x=fc["target_time"], y=fc["mid"], mode="lines",
        line={"color": C.BAND, "width": 1.6}, name="Median forecast",
        legendrank=2, hovertemplate="%{y:,.0f} MW"))
    fig.add_trace(go.Scatter(
        x=fc["target_time"], y=fc["upper95"], mode="lines",
        line={"color": C.BAND_LIGHT, "width": 1.2, "dash": "dot"},
        name="95% upper bound", legendrank=4, hovertemplate="%{y:,.0f} MW"))
    fig.add_trace(go.Scatter(
        x=fc["target_time"], y=fc["mid"] + fc["reserve_ref"], mode="lines",
        line={"color": C.INK2, "width": 1.2, "dash": "dash"},
        name="Committed", legendrank=5, hovertemplate="%{y:,.0f} MW"))
    fig.add_trace(go.Scatter(
        x=shown["target_time"], y=shown["y"], mode="lines",
        line={"color": C.INK, "width": 1.4}, name="Actual", legendrank=1,
        hovertemplate="%{y:,.0f} MW"))
    xlo, xhi = shown["target_time"].min(), fc["target_time"].max()
    legend_done = set()
    for a in alerts:
        if a["step"] > step:
            break
        row = df.iloc[a["step"]]
        if row["target_time"] < xlo:
            continue
        state = "confirmed" if a["state"] == "confirmed" else "watch"
        lname = "Confirmed" if state == "confirmed" else "Watch"
        fig.add_trace(go.Scatter(
            x=[row["target_time"]], y=[row["upper95"]], mode="markers",
            marker=C.marker_style(state, 12),
            name=lname, legendgroup=lname, legendrank=6 if state == "watch" else 7,
            showlegend=lname not in legend_done,
            hovertemplate=(f"{C.KIND_LABEL.get(a['kind'], a['kind'])}: "
                           f"{lname.lower()}<extra></extra>")))
        legend_done.add(lname)
    for lname, state, rank in (("Watch", "watch", 6), ("Confirmed", "confirmed", 7)):
        if lname not in legend_done:  # keep the legend stable during playback
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers", name=lname, legendrank=rank,
                marker=C.marker_style(state, 12), hoverinfo="skip"))
    C.style_fig(fig, 470, top=30)
    fig.update_layout(margin={"l": _PLOT_LEFT}, uirevision="energy-main")
    fig.update_yaxes(title_text="Residual load, MW")
    _time_axes(fig, xlo, xhi)
    return fig


def _reserve_fig(df: pd.DataFrame, step: int) -> go.Figure:
    lo_i = max(0, step - _TRAIL_H + 1)
    shown = df.iloc[lo_i: step + 1]
    fc = df.iloc[lo_i: min(step + 2, len(df))]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fc["target_time"], y=fc["reserve_dynamic"], mode="lines",
        line={"color": C.BAND, "width": 1.6, "shape": "hv"},
        fill="tozeroy", fillcolor="rgba(76, 155, 232, 0.08)",
        name="Recommended reserve", hovertemplate="%{y:,.0f} MW"))
    ref = float(df["reserve_ref"].iloc[0])
    fixed = float(df["reserve_static"].iloc[0])
    C.ref_line(fig, ref, f"Standing reserve {ref:,.0f} MW", position="top left")
    fig.add_hline(y=fixed, line={"color": C.INK3, "width": 1.1, "dash": "dot"},
                  annotation={"text": f"Fixed rule {fixed:,.0f} MW",
                              "font": {"size": 12, "color": C.INK2},
                              "bgcolor": "rgba(12, 23, 34, 0.75)"},
                  annotation_position="bottom left", layer="below")
    C.style_fig(fig, 230, legend=False, top=12)
    fig.update_layout(margin={"l": _PLOT_LEFT}, uirevision="energy-reserve",
                      yaxis_rangemode="tozero")
    fig.update_yaxes(title_text="Reserve, MW", nticks=4)
    _time_axes(fig, shown["target_time"].min(), fc["target_time"].max())
    return fig


def _rollcov_fig(df_full: pd.DataFrame) -> go.Figure:
    x = df_full["target_time"]
    fig = go.Figure()
    for col, name, color, width, dash in (
        ("rollcov_raw", "Quantile model, uncalibrated", C.INK3, 1.2, "dot"),
        ("rollcov_static", "Static conformal (CQR)", C.INK2, 1.3, "solid"),
        ("rollcov_aci", "Adaptive conformal (ACI)", C.BAND, 1.8, "solid"),
    ):
        fig.add_trace(go.Scatter(
            x=x, y=df_full[col], mode="lines", name=name,
            line={"color": color, "width": width, "dash": dash},
            hovertemplate="%{y:.1%}"))
    C.ref_line(fig, 0.9, "Stated 90%", position="bottom right")
    C.style_fig(fig, 300)
    fig.update_layout(yaxis_range=[0.5, 1.0], uirevision="energy-rollcov")
    fig.update_yaxes(title_text="30-day coverage", tickformat=".0%", nticks=6)
    fig.update_xaxes(hoverformat="%d %b %Y")
    return fig


def _live(df, alerts, metrics, mode_override, extra):
    if st.session_state.get("e_dirty"):
        st.rerun()
    ss = st.session_state
    max_step = len(df) - 1
    if ss.e_playing:
        ss.e_step = min(ss.e_step + ss.e_speed, max_step)
        if ss.e_step >= max_step:
            ss.e_playing = False
            st.rerun()
    step = min(int(ss.e_step), max_step)
    row = df.iloc[step]
    unit_mw = float(metrics["unit_mw"])

    watch_state = episodes(df["risk_watch"].to_numpy(dtype=bool), persist=2)
    conf_state = episodes(df["risk_confirmed"].to_numpy(dtype=bool), persist=2)
    unc_state = episodes(df["uncertainty_high"].to_numpy(dtype=bool), persist=2)
    active = int(watch_state[step]) + int(unc_state[step]) + extra
    new = sum(1 for a in alerts if step - 24 < a["step"] <= step)
    crit = bool(conf_state[step])
    score, mode = C.operator_load(active, new, crit)
    if mode_override != "Auto":
        mode = mode_override

    risk = ("confirmed" if conf_state[step]
            else "watch" if watch_state[step] else "normal")
    units = math.ceil(float(row["reserve_dynamic"]) / unit_mw)
    mw = "<small> MW</small>"
    with st.container(key="e_replay_status"):
        st.markdown(C.readouts([
            ("Target hour", f"{row['target_time']:%d %b %H:%M}<small> UTC</small>",
             f"Forecast made {metrics['horizon_h']} h earlier"),
            ("Median forecast", f"{row['mid']:,.0f}{mw}"),
            ("90% interval", f"{row['lo']:,.0f}–{row['hi']:,.0f}{mw}"),
            ("Shortfall risk", C.state_html(risk),
             "Watch: the 95% upper bound needs more than the standing reserve. "
             "Confirmed: so does the 85% bound."),
            ("Uncertainty", C.state_html("watch" if unc_state[step] else "normal",
                                         "Wide" if unc_state[step] else "Typical"),
             f"Interval width {row['width']:,.0f} MW; wind generation now "
             f"{row['wind_now']:,.0f} MW"),
            ("Recommended reserve", f"{row['reserve_dynamic']:,.0f}{mw}",
             f"About {units} fast-start units of {unit_mw:.0f} MW (illustrative)"),
            ("Operator load", f"{score:.2f}",
             f"{active} active alerts, {new} new in the last 24 h, "
             f"{'a' if crit else 'no'} confirmed alert"),
            ("Advisory mode", C.MODE_LABEL[mode], C.MODE_DESCRIPTIONS[mode]),
        ]), unsafe_allow_html=True)

    left, right = st.columns([0.65, 0.35], gap="medium")
    with left:
        st.plotly_chart(_main_fig(df, alerts, step), width="stretch",
                        key="e_main_chart",
                        config={"scrollZoom": False, "displayModeBar": False})
        st.plotly_chart(_reserve_fig(df, step), width="stretch",
                        key="e_reserve_chart",
                        config={"scrollZoom": False, "displayModeBar": False})
        res = metrics["reserve"]
        dyn, fix = res["conformal_dynamic"], res["fixed_rule"]
        st.caption(
            "Recommended reserve is the gap between the 95% upper bound and the "
            "median forecast, so it grows when the forecast is uncertain. Over "
            f"the whole test period it averages {dyn['mean_reserve_mw']:,.0f} MW "
            f"and leaves {C.pct(dyn['shortfall_frequency'])} of hours short, "
            f"against {C.pct(fix['shortfall_frequency'])} for the fixed "
            f"{res['static_reserve_mw']:,.0f} MW rule.")
    with right, st.container(height=700):
        st.markdown('<div class="ua-panel-h">Uncertainty-aware agent</div>'
                    '<p class="ua-panel-s">Flags reserve-shortfall risk and '
                    'unusually wide forecast intervals.</p>',
                    unsafe_allow_html=True)
        sel = C.render_ua_feed(alerts, step, "e_alert_sel", max_items=5)
        st.markdown(f'<div class="ua-panel-h ua-sep">Advisory</div>'
                    f'<p class="ua-panel-s">{C.MODE_LABEL[mode]} mode. '
                    f'{C.MODE_DESCRIPTIONS[mode]}</p>', unsafe_allow_html=True)
        if sel is None:
            st.caption("The advisory appears once the agent raises an alert.")
        else:
            C.render_advisory(sel, mode)


def _mark_dirty() -> None:
    st.session_state.e_dirty = True


def _play_pause() -> None:
    ss = st.session_state
    ss.e_playing = not ss.e_playing
    ss.e_dirty = True


def _restart() -> None:
    ss = st.session_state
    ss.e_step, ss.e_playing = 0, False
    ss.e_dirty = True


def _on_speed() -> None:
    ss = st.session_state
    if ss.e_speed_sel is not None:
        ss.e_speed = ss.e_speed_sel
    ss.e_dirty = True


def _on_slider() -> None:
    ss = st.session_state
    ss.e_step = ss.e_slider
    ss.e_dirty = True


def show() -> None:
    C.reserve_replay_status_space()
    C.reserve_chart_space({
        "e_main_chart": 470, "e_reserve_chart": 230,
        "e_rollcov_chart": 300})
    C.page_header(
        "Energy console",
        "Hourly residual-load forecasts for Finland, three hours ahead. The "
        "agent flags reserve-shortfall risk when the 95% upper bound exceeds "
        "committed capacity, and flags hours when the forecast interval is "
        "unusually wide.")
    df_full = C.load_energy_test()
    metrics = C.load_energy_metrics()
    ss = st.session_state

    tmin = df_full["decision_time"].min()
    tmax = df_full["decision_time"].max()
    dw = metrics["demo_window"]
    d_start = pd.Timestamp(dw["start"])
    d_end = pd.Timestamp(dw["end"])
    if d_start.tzinfo is None:
        d_start = d_start.tz_localize("UTC")
        d_end = d_end.tz_localize("UTC")

    if not ss.get("e_qp_done"):
        qp = st.query_params
        if qp.get("extra"):
            ss.e_extra = int(qp["extra"])

    ss.setdefault("e_playing", False)
    ss.setdefault("e_speed", 24)
    ss.setdefault("e_extra", 0)
    ss.setdefault("e_dirty", False)

    # The replay window comes from the date picker in Settings, which renders
    # at the end of the transport bar: read its committed value up front.
    default_range = (d_start.date(), d_end.date())
    picked = ss.get("e_dates", default_range)
    if isinstance(picked, (tuple, list)) and len(picked) == 2:
        start, end = picked
    else:
        start, end = default_range
    capped = (end - start).days > _MAX_WINDOW_DAYS
    if capped:
        end = start + pd.Timedelta(days=_MAX_WINDOW_DAYS)
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    df = df_full[(df_full["decision_time"] >= start_ts)
                 & (df_full["decision_time"] < end_ts)].reset_index(drop=True)

    if not df.empty:
        # Default position: 12 h before the worst fixed-rule shortfall so the
        # event unfolds when Play is pressed.
        default_step = max(0, int(df["shortfall_static"].to_numpy().argmax()) - 12)
        ss.setdefault("e_step", default_step)
        if not ss.get("e_qp_done"):
            ss.e_qp_done = True
            qp = st.query_params
            if qp.get("hour"):
                ss.e_step = max(0, min(len(df) - 1, int(qp["hour"])))
        ss.e_step = max(0, min(int(ss.e_step), len(df) - 1))

    bar = st.container(horizontal=True, vertical_alignment="center",
                       gap="small", key="e_transport")
    with bar:
        st.button("Pause" if ss.e_playing else "Play",
                  icon=":material/pause:" if ss.e_playing else ":material/play_arrow:",
                  key="e_play", type="primary", on_click=_play_pause,
                  disabled=df.empty)
        st.button("Restart", icon=":material/replay:", key="e_restart",
                  on_click=_restart, disabled=df.empty)
        if not df.empty:
            ss.e_slider = int(ss.e_step)
            st.slider("Replay hour", 0, len(df) - 1,
                      key="e_slider", on_change=_on_slider,
                      label_visibility="collapsed")
            if ss.e_speed not in [4, 24, 48]:
                ss.e_speed = 24
            ss.e_speed_sel = ss.e_speed
            st.segmented_control("Hours per tick", [4, 24, 48],
                                 format_func=lambda v: f"{v} h", key="e_speed_sel",
                                 on_change=_on_speed, label_visibility="collapsed",
                                 help="Replay hours advanced per second of playback")
        with st.popover("Settings", icon=":material/tune:"):
            st.date_input(
                f"Replay window, up to {_MAX_WINDOW_DAYS} days",
                value=default_range,
                min_value=tmin.date(), max_value=tmax.date(), key="e_dates",
                on_change=_mark_dirty)
            mode_label = st.selectbox(
                "Advisory mode", list(_MODES), key="e_mode", on_change=_mark_dirty,
                help="Auto follows the operator-load router")
            extra = st.slider(
                "Concurrent alerts from other assets", 0, 6, key="e_extra",
                on_change=_mark_dirty,
                help="Simulated alert pressure; raises the operator load")
    mode_override = _MODES.get(mode_label, "Auto")

    if df.empty:
        st.warning("No data in the selected window. Pick dates between "
                   f"{tmin:%d %b %Y} and {tmax:%d %b %Y} in Settings.")
        C.footer()
        return
    if capped:
        st.caption(f"Replay window capped at {_MAX_WINDOW_DAYS} days.")
    alerts = C.get_energy_alerts(df)

    ss.e_dirty = False
    st.fragment(run_every=1.0 if ss.e_playing else None)(_live)(
        df, alerts, metrics, mode_override, extra)

    C.section(
        "Does the stated 90% hold as conditions drift?",
        "Rolling 30-day coverage over the whole test period. The uncalibrated "
        "model and the static conformal band drift with the weather regime; "
        "adaptive conformal inference stays at the stated level.")
    st.plotly_chart(_rollcov_fig(df_full), width="stretch",
                    key="e_rollcov_chart",
                    config={"scrollZoom": False, "displayModeBar": False})
    C.footer()
