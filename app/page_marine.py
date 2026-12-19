"""Page 2 — Marine console: live replay of the voyage with UA alerts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import common as C
from stats import wash_hour

_TARGETS = {"kMc": "Compressor health kMc", "kMt": "Turbine health kMt"}
_PART = {"kMc": "compressor", "kMt": "turbine"}
# small charts under the main chart: ship speed first, so "the interval
# widens at low ship speed" can be checked against the band above it
_SENSORS = {"v": ("Ship speed, kn", ".0f"),
            "T48": ("T48 turbine exit, °C", ",.0f"),
            "T2": ("T2 compressor out, °C", ",.0f"),
            "P2": ("P2 compressor out, bar", ".0f")}
_YRANGES = {"kMc": [0.955, 1.005], "kMt": [0.972, 1.004]}
_WINDOW = 240
_MAIN_H, _SPARK_H = 500, 132
_NOTICE_HOURS = 24          # a "what to notice" event stays up this long
_FUEL_MIN_KN = 9            # below 9 kn the simulator's control regime differs
_CONVENTIONAL_ALARM = "Conventional alarm"
_FALSE_ALARM = "False alarm"
_MODES = {"Auto": "Auto", "Focus": "focus", "Standard": "standard",
          "Deep dive": "deep_dive"}
_SPEEDS = [1, 4, 12]
_RANK = {"band": 1, "est": 2, "truth": 3, "alarm": 4, "alarm_false": 5,
         "watch": 6, "confirmed": 7}


def _state_at(row, target: str) -> str:
    if row[f"{target}_confirmed_state"]:
        return "confirmed"
    if row[f"{target}_watch_state"]:
        return "watch"
    return "normal"


def _target_of(a: dict) -> str:
    return "kMc" if a["kind"].startswith("compressor") else "kMt"


def _wash_steps(voy: pd.DataFrame) -> list[int]:
    """The wash hour read from the voyage (hour 560), as a list."""
    w = wash_hour(voy)
    return [] if w is None else [int(w)]


def _story_start(naive: list[dict]) -> int:
    """Restart point: about 20 h before the first conventional alarm (hour
    340 on this voyage), so a full chart window is in view and the first
    alerts arrive within seconds of Play."""
    if not naive:
        return 340
    first = min(a["step"] for a in naive)
    return max(_WINDOW, (first - 20) // 10 * 10)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _x_range(step: int, full: bool) -> tuple[int, int]:
    """Constant time scale: always one full window wide (no rescaling while
    the first 240 h fill in, no degenerate axis at hour 0)."""
    lo = 0 if full else max(0, step - _WINDOW + 1)
    return lo, max(step, lo + _WINDOW - 1)


def _spark_fig(voy: pd.DataFrame) -> go.Figure:
    """The small charts over the whole voyage; each tick only moves their
    axis ranges (see _sparks), so playback does not rebuild them."""
    fig = make_subplots(rows=1, cols=len(_SENSORS), horizontal_spacing=0.085,
                        subplot_titles=[t for t, _ in _SENSORS.values()])
    x = voy["step"]
    for i, (col, (title, fmt)) in enumerate(_SENSORS.items(), start=1):
        fig.add_trace(go.Scatter(
            x=x, y=voy[col], mode="lines",
            line={"color": C.INK2, "width": 1.3,
                  "shape": "hv" if col == "v" else "linear"},
            hovertemplate=f"hour %{{x}}: %{{y:{fmt}}}<extra>{title}</extra>"),
            row=1, col=i)
        fig.update_yaxes(tickformat=fmt, nticks=3, row=1, col=i)
    C.style_fig(fig, _SPARK_H, legend=False, top=24, hovermode="x")
    fig.update_layout(uirevision="marine-sparks")
    fig.update_xaxes(showticklabels=False, showline=False)
    for ann in fig.layout.annotations:
        ann.update(font={"size": 13, "color": C.INK2})
    return fig


def _y_range(vals: np.ndarray) -> list[float]:
    lo, hi = float(np.min(vals)), float(np.max(vals))
    span = max(hi - lo, abs(hi) * 0.02, 1e-6)
    return [lo - 0.12 * span, hi + 0.12 * span]


def _sparks(voy: pd.DataFrame, step: int, xr: tuple[int, int]) -> go.Figure:
    """Per-session small-chart figure: built once, then only its x and y
    ranges follow the replay (about 1 ms per tick instead of ~45 ms)."""
    ss = st.session_state
    fig = ss.get("m_spark_fig")
    if fig is None:
        fig = ss.m_spark_fig = _spark_fig(voy)
    win = voy.iloc[xr[0]: step + 1]
    for i, col in enumerate(_SENSORS, start=1):
        yr = [0, 30] if col == "v" else _y_range(win[col].to_numpy())
        fig.layout[f"yaxis{'' if i == 1 else i}"].range = yr
        fig.layout[f"xaxis{'' if i == 1 else i}"].range = list(xr)
    return fig


def _add_alert_markers(fig: go.Figure, ua: list[dict], naive: list[dict],
                       target: str, row: int, xset: set,
                       legend_done: set, truth: bool = False) -> None:
    for state, lname in (("watch", "Watch"), ("confirmed", "Confirmed")):
        pts = [a for a in ua if _target_of(a) == target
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
    pts = [a for a in naive if _target_of(a) == target and a["step"] in xset]
    groups = ([("naive", [a for a in pts if not (truth and a["is_false"])])]
              + ([("naive_false", [a for a in pts if a["is_false"]])]
                 if truth else []))
    for gkey, gpts in groups:
        if not gpts:
            continue
        false = gkey == "naive_false"
        fig.add_trace(
            go.Scatter(
                x=[a["step"] for a in gpts],
                y=[a["estimate"] for a in gpts], mode="markers",
                marker=C.marker_style("alarm_false" if false else "alarm", 12),
                name=_FALSE_ALARM if false else _CONVENTIONAL_ALARM,
                legendgroup=gkey,
                legendrank=_RANK["alarm_false" if false else "alarm"],
                showlegend=gkey not in legend_done,
                hovertemplate=("hour %{x}: conventional alarm, false "
                               "(simulator truth)<extra></extra>" if false else
                               "hour %{x}: conventional alarm<extra></extra>")),
            row=row, col=1)
        legend_done.add(gkey)


def _main_fig(win: pd.DataFrame, ua: list[dict], naive: list[dict],
              truth: bool, wash_step: int | None,
              thresholds: dict, xr: tuple[int, int] | None = None) -> go.Figure:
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
                line=C.BAND_EDGE, hoverinfo="skip",
                name="90% interval", legendgroup="band", legendrank=_RANK["band"],
                showlegend="band" not in legend_done),
            row=i, col=1)
        legend_done.add("band")
        fig.add_trace(
            go.Scatter(x=x, y=win[f"{target}_mu"], mode="lines",
                       line={"color": C.BAND_LIGHT, "width": 1.6},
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
        _add_alert_markers(fig, ua, naive, target, i, xset, legend_done,
                           truth=truth)
    if wash_step is not None:
        for i in (1, 2):
            fig.add_vline(x=wash_step, line={"color": C.INK3, "width": 1,
                                             "dash": "dot"}, row=i, col=1)
        fig.add_annotation(x=wash_step, y=1.0, yref="y domain", yanchor="bottom",
                           text="Compressor wash", showarrow=False,
                           font={"size": 13, "color": C.INK2}, xanchor="left",
                           xshift=4)
    # legend swatches for marker types not in view yet, so the legend never
    # changes during playback (a [None] point keeps the legend entry)
    swatches = [(_CONVENTIONAL_ALARM, "alarm", "naive"),
                ("Watch", "watch", "Watch"),
                ("Confirmed", "confirmed", "Confirmed")]
    if truth:
        swatches.insert(1, (_FALSE_ALARM, "alarm_false", "naive_false"))
    for lname, kind, done_key in swatches:
        if done_key not in legend_done:
            fig.add_trace(
                go.Scatter(x=[None], y=[None], mode="markers",
                           marker=C.marker_style(kind, 12), hoverinfo="skip",
                           name=lname, legendrank=_RANK[kind], showlegend=True),
                row=1, col=1)
    C.style_fig(fig, _MAIN_H, top=36)
    fig.update_layout(uirevision="marine-main", hovermode="x")
    for i, target in enumerate(_TARGETS, start=1):
        fig.update_yaxes(range=_YRANGES[target], title_text=_TARGETS[target],
                         tickformat=".3f", nticks=5, row=i, col=1)
    if xr is not None:
        fig.update_xaxes(range=list(xr))
    fig.update_xaxes(title_text="Voyage hour", row=2, col=1)
    return fig


# ---------------------------------------------------------------------------
# Readouts
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _fuel_model() -> dict:
    """Extra fuel per unit health loss, per ship speed.

    A linear fit of the simulator's fuel flow against (1 - kMc, 1 - kMt) on
    the held-out test rows (never the replay voyage), relative to the
    healthy-plant flow at that speed. Applied to the replay's 90% health
    intervals it turns the uncertainty into a money range.
    """
    test = C.load_marine_test()
    healthy = C.load_marine_voyage().groupby("v")["mf_healthy"].first()
    out = {}
    for v, g in test.groupby("v"):
        if v < _FUEL_MIN_KN or v not in healthy.index:
            continue
        excess = g["mf"].to_numpy() / float(healthy[v]) - 1.0
        X = np.c_[1.0 - g["kMc"].to_numpy(), 1.0 - g["kMt"].to_numpy()]
        a, b = np.linalg.lstsq(X, excess, rcond=None)[0]
        out[float(v)] = (float(a), float(b), float(healthy[v]))
    return out


def fuel_penalty_range(row, fuel_price: float) -> tuple[float, float] | None:
    """(low, high) extra fuel cost in EUR/day from the health intervals, or
    None below 9 kn. Uses only the estimates, never the simulator truth."""
    m = _fuel_model().get(float(row["v"]))
    if m is None:
        return None
    a, b, mf = m
    per_day = mf * 86400 / 1000 * fuel_price     # tonnes/day x EUR/tonne

    def cost(kmc, kmt):
        return max(0.0, a * (1 - kmc) + b * (1 - kmt)) * per_day

    return (cost(float(row["kMc_hi"]), float(row["kMt_hi"])),
            cost(float(row["kMc_lo"]), float(row["kMt_lo"])))


def _notice(step: int, voy: pd.DataFrame, ua: list[dict], naive: list[dict],
            truth: bool, washes: list[int]) -> str:
    """One hour-aware sentence on what to look at now."""
    events = ([(a["step"], 1, "naive", a) for a in naive]
              + [(a["step"], 2, "ua", a) for a in ua]
              + [(w, 3, "wash", None) for w in washes])
    recent = [e for e in events
              if step - _NOTICE_HOURS * (2 if e[2] == "wash" else 1)
              < e[0] <= step]
    if recent:
        s, _, what, a = max(recent, key=lambda e: (e[0], e[1]))
        if what == "wash":
            return f"Hour {s}: compressor wash. Health jumps back and the alerts clear."
        part = _PART[_target_of(a)]
        if what == "naive":
            ua_state = _state_at(voy.iloc[s], _target_of(a))
            if ua_state == "confirmed":
                msg = (f"Hour {s}: the conventional alarm fires and the agent "
                       "agrees: its whole interval is past the threshold.")
            else:
                msg = (f"Hour {s}: the conventional alarm fires on the {part} "
                       "estimate, but the agent's interval still reaches above "
                       "the threshold, so it "
                       + ("stays on Watch." if ua_state == "watch"
                          else "does not alert."))
            if truth:
                msg += (" Ground truth: a false alarm." if a["is_false"]
                        else " Ground truth: a real crossing.")
            return msg
        if a["state"] == "confirmed":
            return (f"Hour {s}: the whole {part} interval is below the "
                    "threshold, so the agent confirms.")
        if C.low_speed_watch(a):
            return (f"Hour {s}: Watch on the {part}, only because the interval "
                    f"is wide at {a['context']['speed_knots']:.0f} kn. Hard to "
                    "judge at this speed.")
        return (f"Hour {s}: the {part} interval reaches the threshold, so the "
                "agent raises Watch. Keep an eye on it; no action yet.")
    row = voy.iloc[step]
    states = {t: _state_at(row, t) for t in _TARGETS}
    for t, s in states.items():
        if s == "confirmed":
            fix = "washed" if t == "kMc" else "inspected"
            return (f"The {_PART[t]} stays confirmed below its threshold until "
                    f"it is {fix}.")
    for t, s in states.items():
        if s == "watch":
            return (f"The {_PART[t]} interval still reaches the threshold: "
                    "Watch, no action yet.")
    return "Both health intervals are clear of their thresholds. Nothing to act on."


def _routed_mode(step: int, score: float, raw: str) -> tuple[str, int | None]:
    """Auto mode with hysteresis during playback; returns (mode, hour of the
    last switch if it is recent enough to announce)."""
    ss = st.session_state
    r = ss.get("m_route")
    contiguous = r is not None and 0 <= step - r["step"] <= max(_SPEEDS)
    if ss.m_playing and contiguous:
        mode = C.route_mode(score, raw, r["mode"], step - r["since"])
    else:
        mode = raw
    if not contiguous:
        r = {"mode": mode, "since": step, "step": step, "switch_at": None}
    elif mode != r["mode"]:
        r = {"mode": mode, "since": step, "step": step, "switch_at": step}
    else:
        r = {**r, "step": step}
    ss.m_route = r
    sw = r["switch_at"]
    return mode, (sw if sw is not None and 0 <= step - sw <= 24 else None)


# ---------------------------------------------------------------------------
# Live replay (one auto-refreshing fragment: transport, strip, charts, advisory)
# ---------------------------------------------------------------------------

def _transport(ua: list[dict], washes: list[int], max_step: int) -> dict:
    ss = st.session_state
    with st.container(horizontal=True, vertical_alignment="center",
                      gap="small", key="m_transport"):
        st.button("Pause" if ss.m_playing else "Play",
                  icon=":material/pause:" if ss.m_playing else ":material/play_arrow:",
                  key="m_play", type="primary", on_click=_play_pause)
        st.button("Restart", icon=":material/replay:", key="m_restart",
                  on_click=_restart,
                  help=f"Back to hour {ss.m_story_start}, just before the first alerts")
        first = min((a["step"] for a in ua), default=0)
        st.button("First alert", key="m_first", on_click=_jump, args=(first,),
                  disabled=not ua,
                  help="Jump to the hour of the first uncertainty-aware alert")
        if washes:
            st.button("Wash", key="m_wash", on_click=_jump,
                      args=(min(max_step, washes[0] + 30),),
                      help=f"Jump to just after the compressor wash at hour {washes[0]}")
        ss.m_step = max(0, min(int(ss.m_step), max_step))
        ss.m_slider = int(ss.m_step)
        st.slider("Voyage hour", 0, max_step, key="m_slider",
                  on_change=_on_slider, label_visibility="collapsed")
        ss.m_speed_sel = ss.m_speed
        st.segmented_control("Replay speed", _SPEEDS,
                             format_func=lambda v: f"{v} h/s", key="m_speed_sel",
                             on_change=_on_speed)
        ss.m_truth_t = ss.m_truth
        st.toggle("Ground truth", key="m_truth_t", on_change=_on_truth,
                  help="Show the simulator's true health and mark false alarms")
        with st.popover("Settings", icon=":material/tune:"):
            mode_label = st.selectbox(
                "Advisory mode", list(_MODES), key="m_mode", on_change=_mark_dirty,
                help="Auto follows the operator load")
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
    return {"mode_override": _MODES.get(mode_label, "Auto"),
            "extra": int(extra), "fuel_price": float(fuel_price)}


def _live(voy, metrics, ua, naive):
    if st.session_state.get("m_dirty"):
        st.rerun()
    ss = st.session_state
    max_step = len(voy) - 1
    if ss.m_playing:
        ss.m_step = min(ss.m_step + ss.m_speed, max_step)
        if ss.m_step >= max_step:
            ss.m_playing = False
            st.rerun()
    washes = _wash_steps(voy)
    cfg = _transport(ua, washes, max_step)
    step = int(ss.m_step)
    row = voy.iloc[step]

    # ---- operator load: agent alerts, conventional alarms, other assets ----
    states = {t: _state_at(row, t) for t in _TARGETS}
    naive_on = sum(bool(row[f"{t}_naive_state"]) for t in _TARGETS)
    active = sum(s != "normal" for s in states.values()) + naive_on + cfg["extra"]
    new = (sum(1 for a in ua if step - 24 < a["step"] <= step)
           + sum(1 for a in naive if step - 24 < a["step"] <= step))
    crit = any(s == "confirmed" for s in states.values())
    score, raw_mode = C.operator_load(active, new, crit)
    mode, switched_at = _routed_mode(step, score, raw_mode)
    by_hand = cfg["mode_override"] != "Auto"
    if by_hand:
        mode, switched_at = cfg["mode_override"], None

    # ---- status strip ------------------------------------------------------
    pen = fuel_penalty_range(row, cfg["fuel_price"])
    pen_html = ("–<small> below 9 kn</small>" if pen is None else
                f"{pen[0]:,.0f}–{pen[1]:,.0f}")
    with st.container(key="m_replay_status"):
        st.markdown(C.readouts([
            ("Voyage hour", f"{step}"),
            ("Ship speed", f"{row['v']:.0f}<small> kn</small>"),
            ("Compressor", C.state_html(states["kMc"])),
            ("Turbine", C.state_html(states["kMt"])),
            ("Operator load", f"{score:.2f}<small> of 1</small>"),
            ("Advisory mode", C.MODE_LABEL[mode]
             + ("<small> set by hand</small>" if by_hand else "")),
            ("Fuel penalty, €/day", pen_html),
        ]), unsafe_allow_html=True)

    left, right = st.columns([0.6, 0.4], gap="medium")
    with left:
        st.markdown(
            '<div class="ua-notice"><span class="l">What to notice</span>'
            f'{C.esc(_notice(step, voy, ua, naive, ss.m_truth, washes))}</div>',
            unsafe_allow_html=True)
        xr = _x_range(step, ss.m_full)
        win = voy.iloc[xr[0]: step + 1]
        wash_step = next((w for w in washes if w <= step), None)
        st.plotly_chart(
            _main_fig(win, ua, naive, ss.m_truth, wash_step,
                      metrics["thresholds"], xr),
            width="stretch", key="m_main_chart",
            config={"scrollZoom": False, "displayModeBar": False},
        )
        st.caption(
            "In about 9 of 10 hours the true health lies inside the band. "
            "The band widens at low ship speed (first small chart), where the "
            "plant is harder to observe. Fuel penalty: from the two health "
            "intervals at this speed; not modelled below 9 kn.")
        st.plotly_chart(_sparks(voy, step, xr), width="stretch", key="m_sparks",
                        config={"scrollZoom": False, "displayModeBar": False})
        f_ua, f_naive = st.columns(2, gap="medium")
        with f_ua:
            st.markdown('<div class="ua-panel-h">Uncertainty-aware agent</div>'
                        '<p class="ua-panel-s">Watch when the interval reaches '
                        'the threshold; confirmed when all of it is past.</p>'
                        + C.ua_feed_html(ua, step, max_items=5),
                        unsafe_allow_html=True)
        with f_naive:
            st.markdown('<div class="ua-panel-h">Conventional alarms</div>'
                        '<p class="ua-panel-s">Fire when the point estimate is '
                        'below the threshold.</p>', unsafe_allow_html=True)
            C.render_naive_feed(naive, step, ss.m_truth, max_items=5)
    with right:
        why_mode = ("set by hand" if by_hand else
                    f"{active} active alerts, {new} new in 24 h")
        switch = (f' <span class="ua-switch">Switched to '
                  f'{C.MODE_LABEL[mode]} at hour {switched_at}.</span>'
                  if switched_at is not None else "")
        st.markdown('<div class="ua-panel-h">Advisory <span class="ua-panel-m">'
                    f'· {C.MODE_LABEL[mode]} mode: {why_mode}.{switch}</span>'
                    '</div>', unsafe_allow_html=True)
        sel = C.select_ua_alert(ua, step, "m_alert_sel", max_items=5,
                                label="Advisory for", label_visibility="collapsed")
        if sel is None:
            st.caption("The advisory appears once the agent raises an alert.")
        else:
            C.render_advisory(sel, mode, allow_llm=not ss.m_playing,
                              key="m_adv")


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def _mark_dirty() -> None:
    st.session_state.m_dirty = True


def _play_pause() -> None:
    ss = st.session_state
    if not ss.m_playing and int(ss.m_step) >= ss.get("m_max_step", 10**9):
        ss.m_step = ss.m_story_start      # Play at the end replays the story
    ss.m_playing = not ss.m_playing
    ss.m_dirty = True


def _restart() -> None:
    ss = st.session_state
    ss.m_step, ss.m_playing = ss.m_story_start, False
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
    C.reserve_chart_space({"m_main_chart": _MAIN_H, "m_sparks": _SPARK_H})
    C.page_header(
        "Marine console",
        "720 hours of a frigate's gas-turbine plant. The agent confirms an "
        "alert only when the whole 90% health interval is past the threshold.")
    voy = C.load_marine_voyage()
    metrics = C.load_marine_metrics()
    ua = C.get_marine_alerts()
    naive = C.get_naive_alerts()
    max_step = len(voy) - 1

    ss = st.session_state
    ss.m_story_start = _story_start(naive)
    ss.m_max_step = max_step
    ss.setdefault("m_step", 380)
    ss.setdefault("m_playing", False)
    ss.setdefault("m_speed", 4)
    ss.setdefault("m_truth", False)
    ss.setdefault("m_full", False)
    ss.setdefault("m_extra", 0)
    ss.setdefault("m_dirty", False)
    if not ss.get("m_qp_done"):
        ss.m_qp_done = True
        hour = C.qp_int("hour", 0, max_step)
        if hour is not None:
            ss.m_step = hour
        if st.query_params.get("truth") == "1":
            ss.m_truth = True
        extra = C.qp_int("extra", 0, 6)
        if extra is not None:
            ss.m_extra = extra
    if ss.m_speed not in _SPEEDS:
        ss.m_speed = 4

    ss.m_dirty = False
    st.fragment(run_every=1.0 if ss.m_playing else None)(_live)(
        voy, metrics, ua, naive)
    C.footer()
