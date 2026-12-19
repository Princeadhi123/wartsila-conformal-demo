"""Page 5 — Noise stress test: the agent under real-world data messiness.

Everything here is read from the artifacts written by `python -m uaagent.noise`:
synthetic sensor noise, sensor offsets and frozen feeds injected into the same
public datasets the consoles replay.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import common as C
import stats as S

_EDGE = getattr(C, "BAND_EDGE", {"width": 0})   # band outline, if the theme has one
from uaagent.marine import count_raises, episodes

_SCEN = {"matched": "Retrained + recalibrated", "recal": "Recalibrated only",
         "stale": "Not recalibrated"}
_SCEN_HELP = ("Retrained + recalibrated: models retrained and the interval "
              "recalibrated on data with the same noise. Recalibrated only: the "
              "1× models kept, only the interval re-scored on recent noisy data. "
              "Not recalibrated: everything from 1× noise; the sensors degraded "
              "after deployment.")
_SWEEP_LINES = (  # scenario, legend name, colour, width, dash
    ("matched", _SCEN["matched"], C.BAND, 1.8, "solid"),
    ("recal", _SCEN["recal"], C.BAND_LIGHT, 1.4, "dash"),
    ("stale", _SCEN["stale"], C.INK2, 1.4, "solid"),
)
_NORMAL_X = 1.1   # band "back to normal": within 10% of its clean-feed width
# Channels that drift in service: thermocouples, pressure transmitters, flow
# and torque meters. Speed pickups count gear teeth and control outputs are
# not measurements, so neither is shown.
_DRIFT_SENSORS = {
    "T2": "T2 compressor outlet temperature",
    "P2": "P2 compressor outlet pressure",
    "T48": "T48 HP turbine exit temperature",
    "P48": "P48 HP turbine exit pressure",
    "Pexh": "Exhaust gas pressure",
    "mf": "Fuel flow",
    "GTT": "Gas turbine torque",
    "Ts": "Starboard propeller torque",
    "Tp": "Port propeller torque",
}
_FAULT_VIEW = ("2019-08-26", "2020-01-06")


def _scen_label(k) -> str:
    # tolerant of non-string values: some Streamlit test harness versions pass lists
    return _SCEN.get(k, str(k)) if isinstance(k, str) else str(k)


def _times(k: float) -> str:
    return f"{k:g}×"


def _wide_readouts(items: list[tuple]) -> None:
    st.markdown(C.readouts(items).replace('class="ua-ros"', 'class="ua-ros wide"', 1),
                unsafe_allow_html=True)


def _x_levels(fig: go.Figure, levels: list[float], **kw) -> None:
    ticks = [k for k in levels if k in (0, 1, 2, 4, 6, 8)]
    fig.update_xaxes(tickvals=ticks, ticktext=[_times(k) for k in ticks],
                     range=[-0.25, max(levels) + 0.25], **kw)


# ---------------------------------------------------------------------------
# Marine: noisier sensors
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _voyage_view(level: float, scen: str) -> tuple[pd.DataFrame, dict, float]:
    """The kMc trace at one noise level, its debounced alert raises, and the
    largest T48 noise excursion over all levels (a fixed scale for the plot)."""
    all_levels = C.load_noise_voyage()
    clean = all_levels[all_levels["level"] == 0.0].set_index("step")["T48"]
    excursion = float((all_levels["T48"] - all_levels["step"].map(clean)).abs().max())
    trace = all_levels[all_levels["level"] == level].sort_values("step").reset_index(drop=True)
    truth = C.load_marine_voyage()["kMc"].to_numpy()
    mar = C.load_noise_metrics()["marine"]
    thr = mar["thresholds"]["kMc"]
    mu, lo, hi = _scenario_band(trace, scen, mar["targets"]["kMc"]["test"], level)
    trace = trace.assign(mu=mu, lo=lo, hi=hi, truth=truth,
                         t48_noise=trace["T48"].to_numpy() - trace["step"].map(clean).to_numpy())
    raises = {name: count_raises(episodes(flag)) for name, flag in
              (("alarm", mu < thr), ("watch", lo < thr), ("confirmed", hi < thr))}
    # a raise that is already confirmed is drawn as confirmed only
    conf_state = episodes(hi < thr)
    raises["watch"] = [s for s in raises["watch"] if not conf_state[s]]
    return trace, raises, excursion


def _scenario_band(trace: pd.DataFrame, scen: str, test_rows: dict,
                   level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate and interval for one scenario on the replay voyage.

    The saved trace holds the retrained and the not-recalibrated runs.
    "Recalibrated only" keeps the 1× model (the same estimate and spread as
    not recalibrated) with the conformal quantile re-scored at this noise
    level, so it is rebuilt exactly from the not-recalibrated band.
    """
    if scen != "recal":
        return tuple(trace[f"{c}_{scen}"].to_numpy() for c in ("mu", "lo", "hi"))
    q_old = next(r for r in test_rows["stale"] if r["level"] == level)["q"]
    q_new = next(r for r in test_rows["recal"] if r["level"] == level)["q"]
    mu = trace["mu_stale"].to_numpy()
    sigma = (trace["hi_stale"].to_numpy() - trace["lo_stale"].to_numpy()) / (2 * q_old)
    return mu, mu - q_new * sigma, mu + q_new * sigma


def _keep_selection() -> None:
    """Clicking the selected option again must not leave nothing selected."""
    ss = st.session_state
    if ss.get("n_scen") in _SCEN:
        ss["_n_scen_last"] = ss["n_scen"]
    else:
        ss["n_scen"] = ss.get("_n_scen_last", "matched")


def _voyage_fig(trace: pd.DataFrame, raises: dict, thr: float,
                excursion: float) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        row_heights=[0.24, 0.76])
    x = list(trace["step"])
    fig.add_trace(go.Scatter(
        x=x, y=trace["t48_noise"], mode="lines", name="Noise added to T48",
        line={"color": C.INK2, "width": 1}, showlegend=False,
        hovertemplate="hour %{x}: %{y:+.1f} °C<extra>noise on T48</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=x + x[::-1], y=list(trace["hi"]) + list(trace["lo"])[::-1],
        fill="toself", fillcolor=C.BAND_FILL, line=_EDGE,
        hoverinfo="skip", name="90% interval"), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=x, y=trace["mu"], mode="lines", name="Estimate",
        line={"color": C.BAND, "width": 1.3},
        hovertemplate="hour %{x}: %{y:.4f}<extra>estimate</extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=x, y=trace["truth"], mode="lines", name="Ground truth (simulator)",
        line={"color": C.INK, "width": 1.4, "dash": "dot"},
        hovertemplate="hour %{x}: %{y:.3f}<extra>truth</extra>"), row=2, col=1)
    for kind, name in (("alarm", "Conventional alarm"), ("watch", "Watch"),
                       ("confirmed", "Confirmed")):
        steps = raises[kind]
        fig.add_trace(go.Scatter(
            x=steps or [None], y=list(trace["mu"].iloc[steps]) if steps else [None],
            mode="markers", name=name, marker=C.marker_style(kind, 11),
            hovertemplate=f"hour %{{x}}: {name.lower()}<extra></extra>"), row=2, col=1)
    C.ref_line(fig, thr, f"Threshold {thr}", row=2, col=1, position="bottom left")
    wash = S.wash_hour(C.load_marine_voyage())
    if wash is not None:
        fig.add_vline(x=wash, line={"color": C.INK3, "width": 1, "dash": "dot"})
        fig.add_annotation(x=wash, y=1.0, yref="y2 domain", yanchor="bottom",
                           xanchor="left", xshift=4, text="Compressor wash",
                           showarrow=False, font={"size": 12, "color": C.INK2})
    C.style_fig(fig, 480, top=40, hovermode="closest")
    lim = max(1.0, excursion * 1.08)
    tick = max(5, int(excursion // 10) * 10)
    fig.update_yaxes(range=[-lim, lim], tickvals=[-tick, 0, tick], tickformat="+,.0f",
                     title_text="T48 noise, °C", row=1, col=1)
    fig.update_yaxes(range=[0.945, 1.006], tickformat=".3f", nticks=6,
                     title_text="Compressor kMc", row=2, col=1)
    fig.update_xaxes(title_text="Voyage hour", range=[-4, max(x) + 3], row=2, col=1)
    return fig


def _sweep_fig(tm: dict, level: float, levels: list[float]) -> go.Figure:
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=["Interval coverage", "False alarms while healthy",
                                        "Degraded points confirmed"])
    _titles_left(fig, 3)
    keys = ("coverage", "ua_false_alarm_rate", "ua_confirmed_detection_rate")
    for scen, name, color, width, dash in _SWEEP_LINES:
        rows = tm["test"][scen]
        xs = [r["level"] for r in rows]
        for c, key in enumerate(keys, start=1):
            fig.add_trace(go.Scatter(
                x=xs, y=[r[key] for r in rows], mode="lines+markers", name=name,
                legendgroup=scen, showlegend=c == 1,
                line={"color": color, "width": width, "dash": dash},
                marker={"size": 6, "color": color, "line": {"color": C.BG, "width": 1.5}},
                hovertemplate="%{x}×: %{y:.1%}<extra>" + name + "</extra>"), row=1, col=c)
    rows = tm["test"]["matched"]
    fig.add_trace(go.Scatter(
        x=[r["level"] for r in rows], y=[r["naive_false_alarm_rate"] for r in rows],
        mode="lines+markers", name="Conventional alarm, retrained model",
        line={"color": C.INK3, "width": 1.3, "dash": "dot"},
        marker={"symbol": "triangle-up", "size": 7, "color": C.INK3},
        hovertemplate="%{x}×: %{y:.1%}<extra>conventional alarm</extra>"), row=1, col=2)
    _stated_90(fig)
    for c in (1, 2, 3):
        fig.add_vline(x=level, line={"color": C.INK3, "width": 1, "dash": "dot"},
                      row=1, col=c)
    C.style_fig(fig, 330, top=78, hovermode="closest")
    fig.update_layout(legend={"y": 1.2})
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(range=[0, 1.02], row=1, col=1)
    fig.update_yaxes(range=[0, 1.02], row=1, col=3)
    _x_levels(fig, levels, title_text="Sensor noise")
    return fig


def _stated_90(fig: go.Figure, row: int = 1, col: int = 1) -> None:
    """Dashed 90% reference line, named once in the legend."""
    fig.add_hline(y=0.9, line={"color": C.INK2, "width": 1.1, "dash": "dash"},
                  layer="below", row=row, col=col)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="Stated 90%",
                             hoverinfo="skip",
                             line={"color": C.INK2, "width": 1.1, "dash": "dash"}),
                  row=row, col=col)


def _titles_left(fig: go.Figure, cols: int) -> None:
    for i, ann in enumerate(fig.layout.annotations[:cols]):
        dom = fig.layout[f"xaxis{'' if i == 0 else i + 1}"].domain
        ann.update(x=dom[0], xanchor="left", yanchor="bottom",
                   font={"size": 13, "color": C.INK})


def _marine_noise(nm: dict) -> None:
    mar = nm["marine"]
    levels = mar["levels"]
    tm = mar["targets"]["kMc"]
    thr = mar["thresholds"]["kMc"]

    C.section(
        "Marine: noisier sensors",
        "Every sensor reading on the frigate gets extra random noise, up to "
        f"{max(levels):g} times the instruments' normal level. The question is "
        "what happens to the agent's promise, and to its false alarms, when "
        "nobody notices.")
    ss = st.session_state
    ss.setdefault("n_level", 4.0)
    ss.setdefault("n_scen", "matched")
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        st.select_slider("Sensor noise", options=levels, key="n_level",
                         format_func=_times,
                         help="Multiple of each instrument's normal noise. 1× is "
                              "the noise every other page uses.")
        st.segmented_control("Calibration", list(_SCEN), key="n_scen",
                             format_func=_scen_label, help=_SCEN_HELP,
                             on_change=_keep_selection)
    level = float(ss.n_level)
    scen = ss.n_scen if ss.n_scen in _SCEN else "matched"

    row = next(r for r in tm["test"][scen] if r["level"] == level)
    base = next(r for r in tm["test"]["matched"] if r["level"] == 1.0)
    voy = next(r for r in tm["voyage"][scen] if r["level"] == level)
    _wide_readouts([
        ("Interval coverage", f"{C.pct(row['coverage'])}<small> stated 90%</small>",
         "Share of held-out test points inside the 90% interval"),
        ("Interval width", f"{row['mean_width'] / base['mean_width']:.1f}×"
         "<small> the 1× width</small>",
         f"Mean width {row['mean_width']:.4f} on the held-out test set"),
        ("False alarms, conventional", C.pct(row["naive_false_alarm_rate"]),
         "Healthy test points where the point estimate is past the threshold"),
        ("False alarms, agent", C.pct(row["ua_false_alarm_rate"]),
         "Healthy test points where the whole interval is past the threshold"),
        ("Degraded points confirmed", C.pct(row["ua_confirmed_detection_rate"]),
         f"Watch or confirmed: {C.pct(row['ua_watch_or_confirmed_detection_rate'])}"),
        ("Raised while healthy, voyage",
         f"{voy['naive']['n_raises_while_healthy']}<small> conventional </small>"
         f"{voy['ua_confirmed']['n_raises_while_healthy']}<small> agent</small>",
         "Debounced alarm raises on the 720-hour replay voyage while the "
         "compressor was still above the threshold"),
    ])
    trace, raises, excursion = _voyage_view(level, scen)
    st.plotly_chart(_voyage_fig(trace, raises, thr, excursion), width="stretch",
                    key="n_voyage", config=C.CHART_CONFIG)
    st.caption(f"Replay voyage. Top: the noise added to one of the "
               f"{len(nm['marine']['base_noise_rel'])} sensor readings, on a fixed "
               "scale. Bottom: compressor health. The interval widens with the "
               "noise when the agent is recalibrated; without recalibration it "
               "stays narrow and starts to miss the truth.")

    st.markdown('<div class="ua-panel-h" style="margin-top:1.25rem">'
                'Across all noise levels, held-out test set</div>',
                unsafe_allow_html=True)
    st.plotly_chart(_sweep_fig(tm, level, levels), width="stretch",
                    key="n_sweep", config=C.CHART_CONFIG)
    top = max(levels)
    recal8 = next(r for r in tm["test"]["recal"] if r["level"] == top)
    stale8 = next(r for r in tm["test"]["stale"] if r["level"] == top)
    kmt8 = next(r for r in mar["targets"]["kMt"]["test"]["matched"] if r["level"] == top)
    kmc8 = next(r for r in tm["test"]["matched"] if r["level"] == top)
    C.note(
        f"Without recalibration, coverage of the stated 90% interval falls to "
        f"{C.pct(stale8['coverage'])} at {_times(top)} noise and the agent's false "
        f"alarms climb to {C.pct(stale8['ua_false_alarm_rate'])}. Recalibrating "
        "only the interval, which re-scores recent data and needs no retraining, "
        f"brings coverage back to {C.pct(recal8['coverage'])}. That recovery is "
        "expected by construction once the calibration data are as noisy as the "
        "live data. The cost is paid in width: with retrained models at "
        f"{_times(top)}, Confirmed catches only {C.pct(kmc8['ua_confirmed_detection_rate'])} "
        f"of degraded compressor points and {C.pct(kmt8['ua_confirmed_detection_rate'])} "
        "of degraded turbine points, so the watch tier carries the early warning "
        f"({C.pct(kmc8['ua_watch_or_confirmed_detection_rate'])} and "
        f"{C.pct(kmt8['ua_watch_or_confirmed_detection_rate'])}).")
    st.caption(
        "On a ship, coverage cannot be checked directly in service: true "
        "compressor and turbine health is only known after a dry-dock or expert "
        "inspection. A pilot would watch signals that need no health labels, "
        "such as disagreement between redundant sensors, plus occasional checks "
        "such as how much performance a compressor wash recovers.")


# ---------------------------------------------------------------------------
# Marine: a drifting transmitter
# ---------------------------------------------------------------------------

def _bias_table(mar: dict) -> pd.DataFrame:
    rows = []
    for t in ("kMc", "kMt"):
        for r in mar["targets"][t]["bias"]:
            if abs(r["bias"]) == 0.01 and r["sensor"] in _DRIFT_SENSORS:
                rows.append({"target": t, "sensor": r["sensor"], "bias": r["bias"],
                             "fa": r["ua_false_alarm_rate"], "coverage": r["coverage"]})
    df = pd.DataFrame(rows)
    # worst sign per sensor and target
    return df.loc[df.groupby(["target", "sensor"])["fa"].idxmax()].reset_index(drop=True)


def _bias_fig(worst: pd.DataFrame, baselines: dict) -> go.Figure:
    order = (worst.groupby("sensor")["fa"].max().sort_values().index.tolist())
    labels = [_DRIFT_SENSORS[s] for s in order]
    fig = go.Figure()
    for t, name, color in (("kMt", "HP turbine kMt", C.INK2),
                           ("kMc", "Compressor kMc", C.BAND)):
        d = worst[worst["target"] == t].set_index("sensor").loc[order]
        fig.add_trace(go.Bar(
            y=labels, x=d["fa"], orientation="h", name=name, marker_color=color,
            marker_line_width=0,
            # Label only the bars the note below cites; the axis and hover
            # carry the rest.
            text=[C.pct(v) if v >= 0.05 else "" for v in d["fa"]],
            textposition="outside", constraintext="none",
            textfont={"size": 12, "color": C.INK2}, cliponaxis=False,
            customdata=np.c_[d["bias"] * 100, d["coverage"]],
            hovertemplate=("%{y}: offset %{customdata[0]:+.0f}%, false alarms "
                           "%{x:.1%}, coverage %{customdata[1]:.0%}<extra>"
                           + name + "</extra>")))
    base = max(baselines.values())
    fig.add_vline(x=base, line={"color": C.INK2, "width": 1.1, "dash": "dash"})
    fig.add_annotation(x=base, y=1.0, yref="paper", yanchor="bottom", xanchor="left",
                       xshift=4, showarrow=False, text=f"No offset: {C.pct(base)} or less",
                       font={"size": 12, "color": C.INK2})
    C.style_fig(fig, 400, top=46, hovermode="closest")
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08,
                      legend={"y": 1.1, "traceorder": "reversed"})
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=C.LINE,
                     title_text="Agent false alarms while healthy, worse sign of a 1% offset",
                     range=[0, float(worst["fa"].max()) * 1.18])
    fig.update_yaxes(showgrid=False, tickfont={"size": 12.5, "color": C.INK})
    return fig


def _marine_bias(nm: dict) -> None:
    mar = nm["marine"]
    C.section(
        "Marine: a transmitter that drifts",
        "Noise is visible to the interval; a calibration offset is not. Here one "
        "sensor at a time reads 1% high or low while the models and the interval "
        "stay as calibrated.")
    worst = _bias_table(mar)
    baselines = {t: next(r for r in mar["targets"][t]["test"]["matched"]
                         if r["level"] == 1.0)["ua_false_alarm_rate"]
                 for t in ("kMc", "kMt")}
    st.plotly_chart(_bias_fig(worst, baselines), width="stretch", key="n_bias",
                    config=C.CHART_CONFIG)
    t2 = worst[(worst.target == "kMc") & (worst.sensor == "T2")].iloc[0]
    p2 = worst[(worst.target == "kMt") & (worst.sensor == "P2")].iloc[0]
    C.note(
        f"A {t2['bias'] * 100:+.0f}% offset on T2 drives the agent's compressor false "
        f"alarms to {C.pct(t2['fa'])}, and a {p2['bias'] * 100:+.0f}% offset on P2 its "
        f"turbine false alarms to {C.pct(p2['fa'])}: the interval is calibrated for "
        "noise, not for a sensor that is confidently wrong. This is why the agent's "
        "advisories cite the sensor validation procedure (KB-PROC-005) before any "
        "action, and why a pilot would add redundant-channel checks.")


# ---------------------------------------------------------------------------
# Energy: frozen and noisy feeds
# ---------------------------------------------------------------------------

def _fault_fig(fault: pd.DataFrame, f: dict) -> go.Figure:
    lo, hi = pd.Timestamp(_FAULT_VIEW[0]), pd.Timestamp(_FAULT_VIEW[1])
    d = fault[(fault["date"] >= lo) & (fault["date"] <= hi)]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        row_heights=[0.58, 0.42],
                        subplot_titles=["Coverage, rolling 7 days",
                                        "Drift-adaptive band width, rolling 7 days"])
    _titles_left(fig, 1)
    fig.layout.annotations[1].update(x=0, xanchor="left", yanchor="bottom",
                                     font={"size": 13, "color": C.INK})
    for col, name, color, width, dash, rank in (
        ("cov_static_nofault", "Static band, clean feeds", C.INK3, 1.1, "dot", 4),
        ("cov_aci_nofault", "Drift-adaptive band, clean feeds", C.BAND_LIGHT, 1.1, "dot", 3),
        ("cov_static", "Static band, faulty feeds", C.INK2, 1.5, "solid", 2),
        ("cov_aci", "Drift-adaptive band, faulty feeds", C.BAND, 1.9, "solid", 1),
    ):
        fig.add_trace(go.Scatter(
            x=d["date"], y=d[col], mode="lines", name=name, legendrank=rank,
            line={"color": color, "width": width, "dash": dash},
            hovertemplate="%{x|%d %b}: %{y:.1%}<extra>" + name + "</extra>"),
            row=1, col=1)
    for col, name, color, width, dash in (
        ("width_aci_nofault", "Drift-adaptive band, clean feeds", C.BAND_LIGHT, 1.1, "dot"),
        ("width_aci", "Drift-adaptive band, faulty feeds", C.BAND, 1.9, "solid"),
    ):
        fig.add_trace(go.Scatter(
            x=d["date"], y=d[col], mode="lines", name=name, showlegend=False,
            line={"color": color, "width": width, "dash": dash},
            hovertemplate="%{x|%d %b}: %{y:,.0f} MW<extra>" + name + "</extra>"),
            row=2, col=1)
    _stated_90(fig)
    start, end = pd.Timestamp(f["start"]), pd.Timestamp(f["end"])
    for r in (1, 2):
        fig.add_vrect(x0=start, x1=end, fillcolor="rgba(147, 164, 181, 0.10)",
                      line_width=0, layer="below", row=r, col=1)
    fig.add_annotation(x=start, y=1.0, yref="y2 domain", xanchor="left", yanchor="top",
                       xshift=6, yshift=-2,
                       text=f"Feed fault: frozen values and {f['sigma']:.0%} noise",
                       showarrow=False, font={"size": 12, "color": C.INK2})
    C.style_fig(fig, 520, top=64, hovermode="x unified")
    fig.update_layout(legend={"y": 1.1})
    fig.update_yaxes(tickformat=".0%", range=[0.4, 1.02], row=1, col=1)
    fig.update_yaxes(tickformat=",.0f", ticksuffix=" MW", rangemode="tozero",
                     nticks=4, row=2, col=1)
    fig.update_xaxes(tickformat="%d %b", hoverformat="%d %b %Y")
    return fig


def _sweep_energy_fig(en: dict) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=["Forecast error, MAE", "Interval coverage"])
    _titles_left(fig, 2)
    stale, matched = en["sweep"]["stale"], en["sweep"]["matched"]
    xs = [r["level"] for r in stale]

    def line(rows, key, label, color, width, dash, col, above):
        x, y = [r["level"] for r in rows], [r[key] for r in rows]
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines+markers", name=label, showlegend=False,
            line={"color": color, "width": width, "dash": dash},
            marker={"size": 6, "color": color, "line": {"color": C.BG, "width": 1.5}},
            hovertemplate=("σ %{x:.1%}: %{y:,.0f} MW" if key == "mae"
                           else "σ %{x:.1%}: %{y:.1%}") + "<extra>" + label + "</extra>"),
            row=1, col=col)
        fig.add_annotation(x=x[-1], y=y[-1], text=label, showarrow=False,
                           xanchor="right", yanchor="bottom" if above else "top",
                           yshift=7 if above else -7, row=1, col=col,
                           font={"size": 12, "color": C.INK2})

    line(stale, "mae", "Trained on clean history", C.INK2, 1.4, "solid", 1, True)
    line(matched, "mae", "Retrained on noisy history", C.BAND_LIGHT, 1.4, "dash", 1, False)
    fig.add_hline(y=0.9, line={"color": C.INK2, "width": 1.1, "dash": "dash"},
                  layer="below", row=1, col=2)
    line(stale, "coverage_static", "Static conformal (CQR)", C.INK2, 1.4, "solid", 2, False)
    line(stale, "coverage_aci", "Drift-adaptive (ACI), on the stated 90%",
         C.BAND, 1.9, "solid", 2, True)
    C.style_fig(fig, 300, legend=False, top=40, hovermode="closest")
    fig.update_xaxes(tickvals=xs, tickformat=".1%", title_text="Feed noise, share of reading")
    fig.update_yaxes(tickformat=",.0f", ticksuffix=" MW", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", range=[0.6, 1.0], row=1, col=2)
    return fig


def _slow_recovery(fault: pd.DataFrame, f: dict) -> dict | None:
    """How slowly the drift-adaptive band narrows after the fault ends.

    week_ratio: its rolling width over clean-feed width once the rolling window
    no longer holds fault hours; days_to_normal: days after the fault until it
    is within _NORMAL_X of the clean-feed width.
    """
    if not {"width_aci", "width_aci_nofault", "date"} <= set(fault.columns):
        return None
    end = pd.Timestamp(f["end"])
    d = fault[fault["date"] > end].sort_values("date")
    ratio = d["width_aci"] / d["width_aci_nofault"]
    clear = d["date"] >= end + pd.Timedelta(hours=f.get("rolling_window_h", 168))
    if not clear.any():
        return None
    back = d.loc[ratio <= _NORMAL_X, "date"]
    return {"week_ratio": float(ratio[clear].iloc[0]),
            "days_to_normal": int((back.iloc[0] - end).days) if len(back) else None}


def _energy(nm: dict) -> None:
    en = nm["energy"]
    f = en["fault"]
    dur, clean = f["during"], f["same_weeks_without_fault"]
    after = f.get("after_6_weeks") or {}
    fault = C.load_noise_fault()
    C.section(
        "Energy: frozen and noisy feeds",
        f"For {f['weeks']} weeks from {pd.Timestamp(f['start']):%d %B %Y}, the load "
        "and wind feeds that drive the forecast turn unreliable: readings freeze "
        f"for hours at a time and the rest carry {f['sigma']:.0%} noise. The models "
        "are not told.")
    frozen = f["frozen_share_of_hours"]
    mw = "<small> MW</small>"
    _wide_readouts([
        ("Frozen hours, load and wind",
         f"{frozen['load']:.0%}<small> and </small>{frozen['wind']:.0%}"),
        ("Forecast error, MAE", f"{dur['mae']:,.0f}{mw}",
         f"{clean['mae']:,.0f} MW in the same weeks with clean feeds"),
        ("Static band coverage", f"{C.pct(dur['coverage_static'])}"
         f"<small> clean {C.pct(clean['coverage_static'])}</small>"),
        ("Drift-adaptive band coverage", f"{C.pct(dur['coverage_aci'])}"
         f"<small> clean {C.pct(clean['coverage_aci'])}</small>"),
        ("Drift-adaptive band width", f"{dur['width_aci']:,.0f}{mw}",
         f"{clean['width_aci']:,.0f} MW in the same weeks with clean feeds"),
        ("Uncertain-forecast hours", f"{dur['wide_interval_share']:.0%}"
         f"<small> clean {clean['wide_interval_share']:.0%}</small>",
         "Hours where the drift-adaptive band is wider than the console's "
         "forecast-uncertainty-high reference"),
    ])
    st.plotly_chart(_fault_fig(fault, f), width="stretch",
                    key="n_fault", config=C.CHART_CONFIG)
    slow = _slow_recovery(fault, f)
    recovery = ""
    if slow:
        recovery = (" The price comes after: the band narrows again only slowly. A "
                    f"week after the fault ended it was still {slow['week_ratio']:.1f} "
                    "times as wide as with clean feeds"
                    + (f", and it took {slow['days_to_normal']} days to get back to "
                       "normal." if slow["days_to_normal"] is not None else "."))
    elif after.get("coverage_aci") is not None:
        recovery = (f" {f['weeks']} weeks after the fault the band covers "
                    f"{C.pct(after['coverage_aci'])} again.")
    C.note(
        "The static band was calibrated once and has no way to notice the "
        f"fault: its coverage drops to {C.pct(dur['coverage_static'])}. The "
        "drift-adaptive band sees its misses pile up and widens to hold "
        f"{C.pct(dur['coverage_aci'])}. The wide band is a signal in itself: "
        f"{dur['wide_interval_share']:.0%} of the fault hours would raise the "
        "console's uncertain-forecast flag, against "
        f"{clean['wide_interval_share']:.0%} of the same hours with clean feeds."
        + recovery)
    st.caption(
        "In this test the true load stays known every hour, which a real frozen "
        "feed would not allow. A simple check for values that stop changing "
        "would probably catch a frozen feed within hours; it is not tested here.")

    st.markdown('<div class="ua-panel-h" style="margin-top:1.25rem">'
                'Steady feed noise, January 2019 to September 2020</div>',
                unsafe_allow_html=True)
    st.plotly_chart(_sweep_energy_fig(en), width="stretch", key="n_esweep",
                    config=C.CHART_CONFIG)


def show() -> None:
    C.page_header(
        "Noise stress test",
        "Field data is messier than any benchmark: sensors get noisy, drift and "
        "freeze. Here that messiness is injected into both use cases to see what "
        "still holds: the calibrated interval, and the agent's restraint with "
        "alarms.")
    nm = C.load_noise_metrics()
    mar = nm["marine"]["targets"]["kMc"]
    en = nm["energy"]
    f = en["fault"]
    top = max(nm["marine"]["levels"])
    v8 = next(r for r in mar["voyage"]["matched"] if r["level"] == top)
    stale8 = next(r for r in mar["test"]["stale"] if r["level"] == top)
    confirmed_false = max(r["ua_confirmed"]["n_raises_while_healthy"]
                          for r in mar["voyage"]["matched"])
    C.stats([
        (f"{confirmed_false}",
         f"confirmed alerts on a healthy compressor at any noise level up to "
         f"{_times(top)}, once the models are retrained and recalibrated. "
         f"Conventional alarms: {v8['naive']['n_raises_while_healthy']} at "
         f"{_times(top)}."),
        (C.pct(stale8["coverage"], 0),
         f"coverage left of a stated 90% interval at {_times(top)} noise if nobody "
         "recalibrates."),
        (C.pct(f["during"]["coverage_aci"], 0),
         f"coverage of the drift-adaptive energy band through {f['weeks']} weeks "
         "of frozen, noisy feeds, against "
         f"{C.pct(f['during']['coverage_static'], 0)} for a band calibrated once."),
    ])
    tab_n, tab_d, tab_e = st.tabs(["Noisier sensors", "A drifting sensor",
                                   "Frozen grid feeds"])
    with tab_n:
        _marine_noise(nm)
    with tab_d:
        _marine_bias(nm)
    with tab_e:
        _energy(nm)
    rel = nm["marine"].get("base_noise_rel", {})
    rel_txt = ", ".join(f"{v * 100:g}%" for v in sorted(set(rel.values())))
    with st.expander("How the stress test works"):
        st.markdown(
            "- **Marine noise.** Each sensor reading x becomes x(1 + k·r·z), where r "
            f"is the instrument's normal relative noise ({rel_txt}, depending on the "
            "sensor), z is standard normal and k is the multiple on the slider. All "
            "levels share the same random draws, so 1× reproduces the main pipeline "
            "exactly.\n"
            f"- **Three responses.** *{_SCEN['matched']}*: the models and the "
            f"interval are refit at each noise level. *{_SCEN['recal']}*: the 1× "
            "models are kept and only the calibration split is re-scored. "
            f"*{_SCEN['stale']}*: everything stays at 1×, as if the sensors "
            "degraded after deployment.\n"
            "- **Drift.** One sensor at a time is multiplied by 1 ± 1% (and 0.5%, 2% "
            "in the artifacts) on the held-out test set, with the 1× models and "
            "calibration. Speed pickups and the turbine control output are left out "
            "of the chart: they count teeth or are set by the controller, so they do "
            "not drift like transmitters.\n"
            "- **Energy.** Gaussian noise of σ × reading on the load and wind inputs; "
            "the target stays the true residual load. The fault episode freezes "
            f"each feed for about {f['freeze_mean_hours']:g} hours at a time "
            f"({f['freeze_start_prob']:.0%} chance of a freeze starting each hour) "
            f"on top of {f['sigma']:.0%} noise.\n"
            "- **Reproduce.** `python -m uaagent.noise` rebuilds every number on "
            "this page, with seed 7.")
    C.footer()
