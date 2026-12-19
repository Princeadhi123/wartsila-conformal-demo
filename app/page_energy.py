"""Page 3 — Energy console: residual-load forecasting replay."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as C
from uaagent.marine import episodes

_MAX_WINDOW_DAYS = 31
_TRAIL_H = 96
_PLOT_LEFT = 66  # shared left margin so the two replay charts align in time
_SPEEDS = (1, 4, 12)  # replay hours per second of playback
_DEFAULT_SPEED = 4
_MODES = {"Auto": "Auto", "Focus": "focus", "Standard": "standard",
          "Deep dive": "deep_dive"}
# one name per flag across the page
_KIND = {"reserve_shortfall_risk": "Shortfall risk",
         "forecast_uncertainty_high": "Uncertain forecast"}


def _time_axes(fig: go.Figure, xlo, xhi) -> None:
    fig.update_xaxes(range=[xlo, xhi], tickformat="%d %b %Y<br>%H:%M",
                     hoverformat="%d %b %Y %H:%M UTC")
    fig.update_yaxes(tickformat=",.0f", automargin=False)


def _main_fig(df: pd.DataFrame, alerts: list[dict], step: int) -> go.Figure:
    lo_i = max(0, step - _TRAIL_H + 1)
    shown = df.iloc[lo_i: step + 1]
    fc = df.iloc[lo_i: min(step + 2, len(df))]  # + next forecast horizon
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(fc["target_time"]) + list(fc["target_time"])[::-1],
        y=list(fc["hi"]) + list(fc["lo"])[::-1],
        fill="toself", fillcolor=C.BAND_FILL, line=C.BAND_EDGE,
        hoverinfo="skip", name="90% band", legendrank=3))
    fig.add_trace(go.Scatter(
        x=fc["target_time"], y=fc["mid"], mode="lines",
        line={"color": C.BAND_LIGHT, "width": 1.6}, name="Median forecast",
        legendrank=2, hovertemplate="%{y:,.0f} MW"))
    fig.add_trace(go.Scatter(
        x=fc["target_time"], y=fc["committed_static"], mode="lines",
        line={"color": C.INK2, "width": 2},
        name="Committed capacity", legendrank=4, hovertemplate="%{y:,.0f} MW"))
    fig.add_trace(go.Scatter(
        x=shown["target_time"], y=shown["y"], mode="lines",
        line={"color": C.INK, "width": 1.5}, name="Actual", legendrank=1,
        hovertemplate="%{y:,.0f} MW"))
    frozen = shown[shown["flat"].astype(bool)]
    if not frozen.empty:
        fig.add_trace(go.Scatter(
            x=frozen["target_time"], y=frozen["y"], mode="markers",
            marker={"symbol": "x-thin-open", "size": 9,
                    "line": {"color": C.WATCH, "width": 1.6}},
            name="Frozen data", legendrank=8,
            hovertemplate="Frozen source data: %{y:,.0f} MW repeats<extra></extra>"))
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
            x=[row["target_time"]], y=[row["hi"]], mode="markers",
            marker=C.marker_style(state, 12),
            name=lname, legendgroup=lname, legendrank=6 if state == "watch" else 7,
            showlegend=lname not in legend_done,
            hovertemplate=(f"{_KIND.get(a['kind'], a['kind'])}: "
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
        fill="tozeroy", fillcolor="rgba(76, 155, 232, 0.12)",
        name="Recommended reserve", hovertemplate="%{y:,.0f} MW"))
    fixed = float(df["reserve_static"].iloc[0])
    C.ref_line(fig, fixed, f"Fixed reserve {fixed:,.0f} MW", position="top left")
    C.style_fig(fig, 230, legend=False, top=12)
    fig.update_layout(margin={"l": _PLOT_LEFT}, uirevision="energy-reserve",
                      yaxis_rangemode="tozero")
    fig.update_yaxes(title_text="Reserve, MW", nticks=4)
    _time_axes(fig, shown["target_time"].min(), fc["target_time"].max())
    return fig


def daily_rollcov(df_full: pd.DataFrame) -> pd.DataFrame:
    """Rolling 30-day coverage, one point per day (the hourly series is ~15k rows)."""
    cols = ["rollcov_raw", "rollcov_static", "rollcov_aci"]
    d = df_full.set_index("target_time")[cols].resample("D").last()
    return d.dropna(how="all").reset_index()


def _rollcov_fig(df_full: pd.DataFrame) -> go.Figure:
    d = daily_rollcov(df_full)
    fig = go.Figure()
    for col, name, color, width, dash in (
        ("rollcov_raw", "Uncalibrated", C.INK3, 1.2, "dot"),
        ("rollcov_static", "Static conformal", C.INK2, 1.3, "solid"),
        ("rollcov_aci", "Drift-adaptive conformal", C.BAND, 1.8, "solid"),
    ):
        fig.add_trace(go.Scatter(
            x=d["target_time"], y=d[col], mode="lines", name=name,
            line={"color": color, "width": width, "dash": dash},
            hovertemplate="%{y:.1%}"))
    C.ref_line(fig, 0.9, "Stated 90%", position="bottom right")
    C.style_fig(fig, 300)
    fig.update_layout(yaxis_range=[0.5, 1.0], uirevision="energy-rollcov")
    fig.update_yaxes(title_text="30-day coverage", tickformat=".0%", nticks=6)
    fig.update_xaxes(hoverformat="%d %b %Y", tickformat="%b %Y")
    return fig


# ---------------------------------------------------------------------------
# Replay window and defaults
# ---------------------------------------------------------------------------

def window_bounds(start, end) -> tuple:
    """Clamp a picked date range to at most _MAX_WINDOW_DAYS calendar days."""
    capped = (end - start).days + 1 > _MAX_WINDOW_DAYS
    if capped:
        end = start + pd.Timedelta(days=_MAX_WINDOW_DAYS - 1)
    return start, end, capped


def default_step(df: pd.DataFrame, metrics: dict) -> int:
    """Replay start: the pipeline's chosen moment (shortly before an alert that
    precedes a real shortfall), else just before the first shortfall-risk alert."""
    if df.empty:
        return 0
    when = metrics.get("demo_window", {}).get("default_time")
    if when:
        t = pd.Timestamp(when)
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        times = pd.DatetimeIndex(df["decision_time"])
        i = int(times.searchsorted(t))
        if 0 < i < len(df):
            return i
    raised = np.flatnonzero(episodes(df["risk_watch"].to_numpy(dtype=bool), persist=2))
    return max(0, int(raised[0]) - 8) if raised.size else 0


# ---------------------------------------------------------------------------
# Live replay (one auto-refreshing fragment: transport, strip, charts, advisory)
# ---------------------------------------------------------------------------

def _transport(n_rows: int, tmin, tmax, default_range) -> dict:
    ss = st.session_state
    with st.container(horizontal=True, vertical_alignment="bottom",
                      gap="small", key="e_transport"):
        st.button("Pause" if ss.e_playing else "Play",
                  icon=":material/pause:" if ss.e_playing else ":material/play_arrow:",
                  key="e_play", type="primary", on_click=_play_pause,
                  disabled=n_rows == 0)
        st.button("Restart", icon=":material/replay:", key="e_restart",
                  on_click=_restart, disabled=n_rows == 0)
        if n_rows:
            ss.e_slider = int(ss.e_step)
            st.slider("Replay hour", 0, n_rows - 1,
                      key="e_slider", on_change=_on_slider,
                      label_visibility="collapsed")
            ss.e_speed_sel = ss.e_speed
            st.segmented_control("Replay speed", _SPEEDS,
                                 format_func=lambda v: f"{v} h/s", key="e_speed_sel",
                                 on_change=_on_speed)
        with st.popover("Settings", icon=":material/tune:"):
            mode_label = st.selectbox(
                "Advisory mode", list(_MODES), key="e_mode", on_change=_mark_dirty,
                help="Auto follows the operator load")
            extra = st.slider(
                "Concurrent alerts from other assets", 0, 6, key="e_extra",
                on_change=_mark_dirty,
                help="Simulated alert pressure; raises the operator load")
            # last, so its calendar opens below the other settings, not over them
            st.date_input(
                f"Replay window, up to {_MAX_WINDOW_DAYS} days",
                value=default_range,
                min_value=tmin.date(), max_value=tmax.date(), key="e_dates",
                on_change=_mark_dirty)
    return {"mode_override": _MODES.get(mode_label, "Auto"), "extra": int(extra)}


def _routed_mode(step: int, score: float, raw: str) -> str:
    """Auto mode with hysteresis during playback, so it does not flip every tick."""
    ss = st.session_state
    r = ss.get("e_route")
    contiguous = r is not None and 0 <= step - r["step"] <= max(_SPEEDS)
    mode = (C.route_mode(score, raw, r["mode"], step - r["since"])
            if ss.e_playing and contiguous else raw)
    if not contiguous or mode != r["mode"]:
        r = {"mode": mode, "since": step, "step": step}
    else:
        r = {**r, "step": step}
    ss.e_route = r
    return mode


def _live(df, alerts, metrics, window):
    if st.session_state.get("e_dirty"):
        st.rerun()
    ss = st.session_state
    max_step = len(df) - 1
    if ss.e_playing:
        ss.e_step = min(ss.e_step + ss.e_speed, max_step)
        if ss.e_step >= max_step:
            ss.e_playing = False
            st.rerun()
    cfg = _transport(len(df), *window)
    step = min(int(ss.e_step), max_step)
    row = df.iloc[step]
    unit_mw = float(metrics["unit_mw"])
    usual = metrics.get("reserve_alert", {}).get("base_rate_calibration_2018", 0.05)

    watch_state = episodes(df["risk_watch"].to_numpy(dtype=bool), persist=2)
    # same rule as the alert feed: a raised shortfall-risk episode reads Confirmed
    # whenever the hour itself meets the Confirmed level, or Confirmed has persisted
    conf_state = (episodes(df["risk_confirmed"].to_numpy(dtype=bool), persist=2)
                  | (watch_state & df["risk_confirmed"].to_numpy(dtype=bool)))
    unc_state = episodes(df["uncertainty_high"].to_numpy(dtype=bool), persist=2)
    active = int(watch_state[step]) + int(unc_state[step]) + cfg["extra"]
    new = sum(1 for a in alerts if step - 24 < a["step"] <= step)
    crit = bool(conf_state[step])
    score, raw_mode = C.operator_load(active, new, crit)
    by_hand = cfg["mode_override"] != "Auto"
    mode = cfg["mode_override"] if by_hand else _routed_mode(step, score, raw_mode)

    risk = ("confirmed" if conf_state[step]
            else "watch" if watch_state[step] else "normal")
    chance = (f"<small> {float(row['shortfall_prob']):.0%}</small>"
              if "shortfall_prob" in row.index else "")
    units = math.ceil(float(row["reserve_dynamic"]) / unit_mw)
    mw = "<small> MW</small>"
    with st.container(key="e_replay_status"):
        st.markdown(C.readouts([
            (f"Target hour, {row['target_time']:%Y} UTC", f"{row['target_time']:%d %b %H:%M}",
             f"Forecast made {metrics['horizon_h']} h earlier"),
            ("Median forecast", f"{row['mid']:,.0f}{mw}"),
            ("90% band", f"{row['lo']:,.0f}–{row['hi']:,.0f}{mw}"),
            ("Shortfall risk", C.state_html(risk) + chance,
             f"Chance that load exceeds committed capacity; usually about "
             f"{usual:.0%}"),
            ("Uncertain forecast", C.state_html("watch", "Yes") if unc_state[step]
             else C.state_html("normal", "No"),
             f"Band width {row['width']:,.0f} MW; wind generation now "
             f"{row['wind_now']:,.0f} MW"),
            ("Recommended reserve", f"{row['reserve_dynamic']:,.0f}{mw}",
             f"About {units} fast-start units of {unit_mw:.0f} MW (illustrative)"),
            ("Operator load", f"{score:.2f}<small> of 1</small>"),
            ("Advisory mode", C.MODE_LABEL[mode]
             + ("<small> set by hand</small>" if by_hand else "")),
        ]), unsafe_allow_html=True)

    res = metrics["reserve"]
    left, right = st.columns([0.65, 0.35], gap="medium")
    with left:
        st.plotly_chart(_main_fig(df, alerts, step), width="stretch",
                        key="e_main_chart",
                        config={"scrollZoom": False, "displayModeBar": False})
        st.caption(
            "How to read: in about 9 of 10 hours the actual load falls inside "
            "the blue band. Committed capacity = median forecast + a fixed "
            f"{res['static_reserve_mw']:,.0f} MW reserve. Watch and Confirmed "
            "mark hours when load is two and three times as likely as usual to "
            "exceed it. × marks frozen source data: one value repeated, not "
            "real load.")
        st.plotly_chart(_reserve_fig(df, step), width="stretch",
                        key="e_reserve_chart",
                        config={"scrollZoom": False, "displayModeBar": False})
        dyn, fix = res["conformal_dynamic"], res["fixed_rule"]
        st.caption(
            "Recommended reserve = 95% upper bound (top of the band) − median "
            "forecast, so it grows when the forecast is uncertain. Over "
            f"2019–2020 it averaged {dyn['mean_reserve_mw']:,.0f} MW and left "
            f"{C.pct(dyn['shortfall_frequency'])} of hours short, against "
            f"{C.pct(fix['shortfall_frequency'])} for the fixed reserve.")
    with right:
        any_alert = any(a["step"] <= step for a in alerts)
        feed = (C.ua_feed_html(alerts, step, max_items=5) if any_alert else
                '<p class="ua-panel-s">No alerts yet in this window. The agent '
                'warns when load may exceed committed capacity or the forecast '
                'is unusually uncertain.</p>')
        st.markdown('<div class="ua-panel-h">Uncertainty-aware agent</div>'
                    '<p class="ua-panel-s">Shortfall risk: Watch when load is '
                    'twice as likely as usual to exceed committed capacity, '
                    'Confirmed at three times. Also flags uncertain forecasts.</p>'
                    + feed, unsafe_allow_html=True)
        st.markdown(
            '<div class="ua-panel-h ua-sep">Conventional alarms</div>'
            '<p class="ua-panel-s">None to show: committed capacity is the '
            'median forecast plus a fixed reserve, so the point estimate can '
            'never exceed it. The conventional baseline here is that fixed '
            f'reserve (left, lower chart). It left '
            f'{C.pct(fix["shortfall_frequency"])} of 2019–2020 hours short, '
            f'against {C.pct(dyn["shortfall_frequency"])} for the recommended '
            'reserve.</p>', unsafe_allow_html=True)
        why_mode = ("set by hand in Settings" if by_hand else
                    f"operator load {score:.2f}")
        st.markdown(f'<div class="ua-panel-h ua-sep">Advisory</div>'
                    f'<p class="ua-panel-s">{C.MODE_LABEL[mode]} mode, '
                    f'{why_mode}.</p>', unsafe_allow_html=True)
        sel = C.select_ua_alert(alerts, step, "e_alert_sel", max_items=5,
                                label="Advisory for", label_visibility="collapsed")
        if sel is None:
            st.caption("The advisory appears once the agent raises an alert.")
        else:
            C.render_advisory(sel, mode, allow_llm=not ss.e_playing, key="e_adv")


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def _mark_dirty() -> None:
    st.session_state.e_dirty = True


def _play_pause() -> None:
    ss = st.session_state
    if not ss.e_playing and int(ss.e_step) >= ss.get("e_max_step", 10**9):
        ss.e_step = 0  # Play at the last hour starts the window again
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
        "Hourly forecasts of Finland's residual load (demand minus wind), three "
        "hours ahead, replayed from 2019–2020 data. The agent warns when load "
        "may exceed committed capacity and when a forecast is unusually "
        "uncertain.")
    df_full = C.load_energy_test()
    metrics = C.load_energy_metrics()
    ss = st.session_state

    tmin = df_full["decision_time"].min()
    tmax = df_full["decision_time"].max()
    dw = metrics["demo_window"]
    default_range = (pd.Timestamp(dw["start"]).date(), pd.Timestamp(dw["end"]).date())

    ss.setdefault("e_playing", False)
    ss.setdefault("e_speed", _DEFAULT_SPEED)
    ss.setdefault("e_extra", 0)
    ss.setdefault("e_dirty", False)
    if ss.e_speed not in _SPEEDS:
        ss.e_speed = _DEFAULT_SPEED

    # The replay window comes from the date picker in Settings, which renders
    # in the transport bar: read its committed value up front.
    picked = ss.get("e_dates", default_range)
    if isinstance(picked, (tuple, list)) and len(picked) == 2 and all(picked):
        start, end = picked
    else:
        start, end = default_range
    start, end, capped = window_bounds(start, end)
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    df = df_full[(df_full["decision_time"] >= start_ts)
                 & (df_full["decision_time"] < end_ts)].reset_index(drop=True)
    if "flat" not in df:
        df["flat"] = False
    window = (tmin, tmax, default_range)

    if df.empty:
        ss.e_playing = False
        _transport(0, *window)
        st.warning("No data in the selected window. Pick dates between "
                   f"{tmin:%d %b %Y} and {tmax:%d %b %Y} in Settings.")
        C.footer()
        return

    max_step = len(df) - 1
    ss.e_max_step = max_step
    ss.setdefault("e_step", default_step(df, metrics))
    if not ss.get("e_qp_done"):
        ss.e_qp_done = True
        hour = C.qp_int("hour", 0, max_step)
        if hour is not None:
            ss.e_step = hour
        extra = C.qp_int("extra", 0, 6)
        if extra is not None:
            ss.e_extra = extra
    ss.e_step = max(0, min(int(ss.e_step), max_step))
    if capped:
        st.caption(f"Replay window capped at {_MAX_WINDOW_DAYS} days.")
    alerts = C.get_energy_alerts(df)

    ss.e_dirty = False
    st.fragment(run_every=1.0 if ss.e_playing else None)(_live)(
        df, alerts, metrics, window)

    steps = {s["step"]: s["coverage"] for s in metrics.get("coverage_steps", [])}
    lede = ("Rolling 30-day coverage, one point per day. The uncalibrated model "
            "and the static band, calibrated once on 2018, drift with the "
            "weather; the drift-adaptive band stays near 90%.")
    if {"raw", "static", "adaptive"} <= steps.keys():
        lede += (f" Whole period: {C.pct(steps['raw'])} → "
                 f"{C.pct(steps['static'])} → {C.pct(steps['adaptive'])}.")
    C.section("Does the stated 90% hold as conditions drift?", lede)
    st.plotly_chart(_rollcov_fig(df_full), width="stretch",
                    key="e_rollcov_chart",
                    config={"scrollZoom": False, "displayModeBar": False})
    C.footer()
