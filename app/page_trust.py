"""Page 4 — Validation: held-out evidence, calibration and a live confidence dial."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import common as C
from uaagent.alerts import interval_stats_at_level

_TARGETS = {"kMc": "Compressor kMc", "kMt": "HP turbine kMt"}
_LEVELS = list(range(50, 100))


def _f4(x) -> str:
    return "–" if x is None else f"{x:.4f}"


def _mw(x) -> str:
    return "–" if x is None else f"{x:,.0f}"


def _num(x, spec: str = ".0f") -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "–"
    return format(x, spec)


def _ref_legend(fig: go.Figure, name: str) -> None:
    """Name a reference line in the legend when an end label would collide."""
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name,
                             hoverinfo="skip",
                             line={"color": C.INK2, "width": 1.1, "dash": "dash"}))


def _title_left(fig: go.Figure, cols: int) -> None:
    """Left-align make_subplots titles over each column."""
    for ann in fig.layout.annotations:
        ann.update(font={"size": 13, "color": C.INK}, xanchor="left", yanchor="bottom")
    for i, ann in enumerate(fig.layout.annotations[:cols]):
        dom = fig.layout[f"xaxis{'' if i == 0 else i + 1}"].domain
        ann.update(x=dom[0])


# ---------------------------------------------------------------------------
# Marine
# ---------------------------------------------------------------------------

def _speed_fig(mm: dict) -> go.Figure:
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True,
                        vertical_spacing=0.1, horizontal_spacing=0.07,
                        subplot_titles=list(_TARGETS.values()))
    _title_left(fig, 2)
    for c, t in enumerate(_TARGETS, start=1):
        bs = pd.DataFrame(mm["targets"][t]["test"]["by_speed"])
        for key_cov, key_w, name, color, width in (
            ("coverage_split", "width_split", "Constant width", C.INK2, 1.3),
            ("coverage_adaptive", "width_adaptive", "Adaptive", C.BAND, 1.8),
        ):
            show = c == 1
            fig.add_trace(go.Scatter(
                x=bs["v"], y=bs[key_cov], mode="lines+markers", name=name,
                legendgroup=name, showlegend=show,
                line={"color": color, "width": width},
                marker={"size": 7, "color": color, "line": {"color": C.BG, "width": 1.5}},
                hovertemplate="%{x} kn: %{y:.1%}<extra>" + name + "</extra>"),
                row=1, col=c)
            fig.add_trace(go.Scatter(
                x=bs["v"], y=bs[key_w], mode="lines+markers", name=name,
                legendgroup=name, showlegend=False,
                line={"color": color, "width": width},
                marker={"size": 7, "color": color, "line": {"color": C.BG, "width": 1.5}},
                hovertemplate="%{x} kn: %{y:.4f}<extra>" + name + "</extra>"),
                row=2, col=c)
        fig.add_hline(y=0.9, line={"color": C.INK2, "width": 1.1, "dash": "dash"},
                      layer="below", row=1, col=c)
    _ref_legend(fig, "Stated 90%")
    C.style_fig(fig, 470, top=58, hovermode="closest")
    fig.update_layout(legend={"y": 1.08})
    fig.update_yaxes(range=[0.6, 1.02], tickformat=".0%", row=1)
    fig.update_yaxes(tickformat=".3f", rangemode="tozero", row=2)
    fig.update_yaxes(title_text="Coverage", row=1, col=1)
    fig.update_yaxes(title_text="Mean interval width", row=2, col=1)
    fig.update_xaxes(title_text="Ship speed, kn", row=2)
    return fig


def _calib_fig(mm: dict) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.07,
                        subplot_titles=list(_TARGETS.values()))
    _title_left(fig, 2)
    for c, t in enumerate(_TARGETS, start=1):
        cc = pd.DataFrame(mm["targets"][t]["test"]["calibration_curve"])
        fig.add_trace(go.Scatter(
            x=[0.5, 1], y=[0.5, 1], mode="lines", name="Perfect calibration",
            legendgroup="diag", showlegend=c == 1, hoverinfo="skip",
            line={"color": C.INK3, "width": 1.1, "dash": "dash"}), row=1, col=c)
        for key, name, color, width in (("split", "Constant width", C.INK2, 1.3),
                                        ("adaptive", "Adaptive", C.BAND, 1.8)):
            fig.add_trace(go.Scatter(
                x=cc["nominal"], y=cc[key], mode="lines+markers", name=name,
                legendgroup=name, showlegend=c == 1,
                line={"color": color, "width": width},
                marker={"size": 7, "color": color, "line": {"color": C.BG, "width": 1.5}},
                hovertemplate="nominal %{x:.0%}: %{y:.1%}<extra>" + name + "</extra>"),
                row=1, col=c)
    C.style_fig(fig, 320, top=58, hovermode="closest")
    fig.update_layout(legend={"y": 1.13})
    fig.update_xaxes(range=[0.48, 0.97], tickformat=".0%", title_text="Stated coverage")
    fig.update_yaxes(range=[0.48, 0.97], tickformat=".0%")
    fig.update_yaxes(title_text="Measured coverage", row=1, col=1)
    return fig


def _marine(mm: dict) -> None:
    n = mm["n"]
    C.section(
        "Alert quality on held-out data",
        f"{n['test']:,} test rows: a random fifth of the simulator grid, kept "
        "out of training and calibration. Each row is a combination of speed "
        "and health state the models never saw, although most of those health "
        "states appear in training at other speeds. The replay voyage's "
        f"{n['held_out_cells']} health states are held out at every speed. A "
        "conventional alarm fires when the point estimate is past the "
        "threshold; the agent confirms only when the whole 90% interval is.")
    cols = st.columns(2, gap="large")
    for col, (t, name) in zip(cols, _TARGETS.items()):
        s = mm["targets"][t]["test"]
        with col:
            st.markdown(f'<div class="ua-panel-h">{name}</div>', unsafe_allow_html=True)
            C.table(["", "Conventional alarm", "Uncertainty-aware"], [
                ["False alarms while healthy", C.pct(s["naive_false_alarm_rate"]),
                 C.pct(s["ua_false_alarm_rate"])],
                ["Precision", C.pct(s["naive_precision"]), C.pct(s["ua_precision"])],
                ["Degraded points detected", C.pct(s["naive_detection_rate"]),
                 C.pct(s["ua_confirmed_rate_when_degraded"])],
                ["Degraded points on watch or confirmed", "–",
                 C.pct(s["ua_watch_or_confirmed_when_degraded"])],
                ["Healthy points on watch", "–", C.pct(s["ua_watch_rate_when_healthy"])],
            ], emphasis_cols=(2,))
    C.note(
        "The trade-off, stated plainly: when the plant is healthy the "
        "conventional alarm is wrong about 1 time in 20, and a confirmed "
        "alert almost never is. The price is that confirmed alerts come later "
        "and cover fewer degraded points. The watch tier keeps the early "
        "warning and asks the operator to gather evidence rather than act.")

    C.section("Interval quality")
    rows = []
    for t, name in _TARGETS.items():
        s = mm["targets"][t]["test"]
        rows.append([name, _f4(s["rmse"]), C.pct(s["coverage_split"]),
                     C.pct(s["coverage_adaptive"]), _f4(s["mean_width_split"]),
                     _f4(s["mean_width_adaptive"])])
    C.table(["", "RMSE", "Coverage, constant width", "Coverage, adaptive",
             "Mean width, constant", "Mean width, adaptive"],
            rows, emphasis_cols=(3, 5))

    worst = min(((r["coverage_adaptive"], r["v"], name)
                  for t, name in _TARGETS.items()
                  for r in mm["targets"][t]["test"]["by_speed"]))
    C.section(
        "Coverage by ship speed",
        "Constant-width intervals under-cover at 3 kn, where the plant's "
        "health is hardest to observe; the adaptive interval widens there and "
        "holds the stated level. It does not hold it at every speed: the "
        f"lowest is {C.pct(worst[0])} for {worst[2]} at "
        f"{worst[1]:.0f} kn. The 90% is an average over all test rows, not a "
        "promise for each speed.")
    st.plotly_chart(_speed_fig(mm), width="stretch", key="t_speed",
                    config=C.CHART_CONFIG)

    C.section("Calibration across confidence levels")
    st.plotly_chart(_calib_fig(mm), width="stretch", key="t_calib",
                    config=C.CHART_CONFIG)

    C.section(
        "Alert episodes on the replay voyage",
        "Debounced raises over 720 hours, with a compressor wash at hour 560.")
    rows, em_rows = [], []
    for t, name in _TARGETS.items():
        ep = mm["targets"][t]["voyage"]["episodes"]
        for label, key in (("Conventional alarm", "naive"),
                           ("Watch", "ua_watch"),
                           ("Confirmed", "ua_confirmed")):
            e = ep[key]
            if key == "ua_confirmed":
                em_rows.append(len(rows))
            rows.append([name if key == "naive" else "", label, e["n_raises"],
                         e["n_false_raises"], _num(e["first_true_raise"]),
                         _num(e["detection_delay_steps"]),
                         e["steps_in_false_alarm"]])
    C.table(["Target", "Feed", "Raises", "Raised while healthy",
             "First true raise, hour", "Delay, hours",
             "Hours alerting while healthy"],
            rows, align="llrrrrr", emphasis_rows=tuple(em_rows))
    st.caption("Watch raises while the plant is still healthy are the intended "
               "early warning: they ask for evidence, not action.")


# ---------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------

def _monthly_fig(em: dict) -> go.Figure:
    bm = pd.DataFrame(em["by_month"])
    x = pd.to_datetime(bm["month"])
    fig = go.Figure()
    for col, name, color, width, dash in (
        ("coverage_raw", "Quantile model, uncalibrated", C.INK3, 1.2, "dot"),
        ("coverage_static", "Static conformal (CQR)", C.INK2, 1.3, "solid"),
        ("coverage_aci", "Adaptive conformal (ACI)", C.BAND, 1.8, "solid"),
    ):
        fig.add_trace(go.Scatter(
            x=x, y=bm[col], mode="lines+markers", name=name,
            line={"color": color, "width": width, "dash": dash},
            marker={"size": 6, "color": color, "line": {"color": C.BG, "width": 1.5}},
            hovertemplate="%{y:.1%}"))
    C.ref_line(fig, 0.9, "Stated 90%", position="bottom right")
    C.style_fig(fig, 320)
    fig.update_layout(yaxis_range=[0.55, 1.0])
    fig.update_yaxes(tickformat=".0%", title_text="Monthly coverage")
    fig.update_xaxes(hoverformat="%b %Y", tickformat="%b %Y")
    return fig


def _energy_calib_fig(em: dict) -> go.Figure:
    cc = pd.DataFrame(em["calibration_curve"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0.5, 1], y=[0.5, 1], mode="lines", name="Perfect calibration",
        hoverinfo="skip", line={"color": C.INK3, "width": 1.1, "dash": "dash"}))
    fig.add_trace(go.Scatter(
        x=cc["nominal"], y=cc["cqr_static"], mode="lines+markers",
        name="Static conformal (CQR)", line={"color": C.INK2, "width": 1.4},
        marker={"size": 7, "color": C.INK2, "line": {"color": C.BG, "width": 1.5}},
        hovertemplate="nominal %{x:.0%}: %{y:.1%}<extra></extra>"))
    C.style_fig(fig, 320, hovermode="closest")
    fig.update_xaxes(range=[0.48, 0.97], tickformat=".0%", title_text="Stated coverage")
    fig.update_yaxes(range=[0.48, 0.97], tickformat=".0%", title_text="Measured coverage")
    return fig


def _energy(em: dict) -> None:
    cov, wid, wm = em["coverage"], em["mean_width_mw"], em["worst_month_coverage"]
    acc = em["accuracy"]
    C.section(
        "Interval methods on the test period",
        f"{em['n']['test']:,} hourly forecasts from January 2019 to September "
        "2020, after training on 2015 to 2017 and calibrating on 2018. Model "
        f"error is {acc['mae_model']:,.0f} MW MAE against "
        f"{acc['mae_persistence']:,.0f} MW for persistence; only calibrated "
        "intervals make that skill usable for reserve sizing.")
    C.table(["Method", "Coverage", "Mean width, MW", "Worst month"], [
        ["Quantile model, uncalibrated", C.pct(cov["raw_quantile_regression"]),
         _mw(wid["raw_quantile_regression"]), C.pct(wm["coverage_raw"])],
        ["Constant-width split conformal", C.pct(cov["split_constant_width"]),
         _mw(wid["split_constant_width"]), "–"],
        ["Static conformal (CQR)", C.pct(cov["cqr_static"]), _mw(wid["cqr_static"]),
         C.pct(wm["coverage_static"])],
        ["Adaptive conformal (ACI)", C.pct(cov["cqr_aci"]), _mw(wid["cqr_aci"]),
         C.pct(wm["coverage_aci"])],
    ], emphasis_rows=(3,))

    left, right = st.columns([0.62, 0.38], gap="large")
    with left:
        st.markdown('<div class="ua-panel-h">Coverage month by month</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(_monthly_fig(em), width="stretch", key="t_monthly",
                        config=C.CHART_CONFIG)
    with right:
        st.markdown('<div class="ua-panel-h">Calibration of the static band</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(_energy_calib_fig(em), width="stretch", key="t_ecalib",
                        config=C.CHART_CONFIG)

    et = C.load_energy_test()
    bias = et["y"] - et["mid"]  # negative: the forecast was too high
    a0 = em["alerts"]["risk_watch"]
    C.section(
        "What do the flags mark?",
        "Flagged hours have larger forecast errors, but mostly in the safe "
        "direction: the forecast was too high. Under the fixed reserve rule, "
        "shortfalls are only slightly more common when a flag is up "
        f"({C.pct(a0['fixed_rule_shortfall_rate_when_flagged'])} of hours, "
        f"against {C.pct(a0['fixed_rule_shortfall_rate_when_not_flagged'])}). "
        "So the flags mark uncertain hours; they do not yet predict "
        "shortfalls. Tuning them against real shortfalls is pilot work.")
    rows = []
    for flag, label in (("risk_watch", "Shortfall risk, watch"),
                        ("risk_confirmed", "Shortfall risk, confirmed"),
                        ("uncertainty_high", "Wide interval")):
        a = em["alerts"][flag]
        f = et[flag].astype(bool)
        rows.append([label, C.pct(a["share_of_hours"]),
                     _mw(a["mean_abs_error_mw_when_flagged"]),
                     _mw(a["mean_abs_error_mw_when_not_flagged"]),
                     f"{bias[f].mean():+,.0f}",
                     C.pct(a["fixed_rule_shortfall_rate_when_flagged"]),
                     C.pct(a["fixed_rule_shortfall_rate_when_not_flagged"])])
    C.table(["Flag", "Share of hours", "Error when flagged, MW",
             "Error otherwise, MW", "Mean bias when flagged, MW",
             "Shortfall hours, flagged", "Shortfall hours, otherwise"],
            rows, emphasis_cols=(4, 5))
    st.caption("Error is the mean absolute error of the median forecast. Bias "
               "is actual minus forecast: negative means the forecast was too "
               "high. Shortfall hours are measured against the fixed reserve rule.")

    C.section("Reserve policies, as measured")
    r = em["reserve"]
    rows = []
    for label, key in (("Fixed rule", "fixed_rule"),
                       ("Recommended, conformal dynamic", "conformal_dynamic"),
                       ("Fixed rule tuned in hindsight to the same shortfall rate",
                        "fixed_rule_matched_to_dynamic_shortfall")):
        d = r[key]
        rows.append([label, _mw(d["mean_reserve_mw"]), C.pct(d["shortfall_frequency"]),
                     _mw(d["mean_shortfall_mw_when_short"]), _mw(d["p99_shortfall_mw"]),
                     _mw(d["max_shortfall_mw"])])
    C.table(["Policy", "Mean reserve, MW", "Hours short", "Mean shortfall, MW",
             "99th percentile shortfall, MW", "Largest shortfall, MW"],
            rows, emphasis_rows=(1,))
    # the source series holds runs where the "actual" load repeats one value
    run = (et["y"] != et["y"].shift()).cumsum()
    flat = et.groupby(run)["y"].transform("size") >= 4
    if flat.any():
        worst = et.loc[et["shortfall_static"].idxmax()]
        if flat[et["shortfall_static"].idxmax()]:
            st.caption(
                "The largest shortfalls fall on "
                f"{worst['target_time']:%d %B %Y}, inside {int(flat.sum())} hours "
                "where the source data repeats one load value, most likely a "
                "gap in the data rather than a real event. Leaving those hours "
                "out, the largest shortfall is "
                f"{_mw(et.loc[~flat, 'shortfall_static'].max())} MW for the fixed "
                f"rule and {_mw(et.loc[~flat, 'shortfall_dynamic'].max())} MW for "
                "the dynamic rule.")
    C.note(
        "An honest reading: on this public dataset the dynamic rule keeps the "
        "stated risk level and cuts the 99th-percentile shortfall, but holds "
        "more reserve on average than a fixed rule tuned in hindsight. Without "
        "weather forecasts or plant-level signals the intervals are calibrated "
        "but not yet sharp, and sharper inputs are what a pilot with "
        "operational data would add.")


# ---------------------------------------------------------------------------
# Confidence dial
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _level_sweep() -> pd.DataFrame:
    mm = C.load_marine_metrics()
    scores = C.load_cal_scores()
    test = C.load_marine_test()
    rows = []
    for t in _TARGETS:
        for lv in _LEVELS:
            s = interval_stats_at_level(test, t, scores[f"{t}_norm"],
                                        mm["thresholds"][t], lv / 100)
            rows.append({"target": t, "level": lv, **s})
    return pd.DataFrame(rows)


def _dial_fig(sweep: pd.DataFrame, level: int) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=["Degraded points confirmed",
                                        "False alarms while healthy"])
    _title_left(fig, 2)
    for t, color, width in (("kMc", C.BAND, 1.8), ("kMt", C.INK2, 1.4)):
        d = sweep[sweep["target"] == t]
        for c, key in ((1, "confirmed_detection"), (2, "false_alarm_rate")):
            fig.add_trace(go.Scatter(
                x=d["level"] / 100, y=d[key], mode="lines", name=_TARGETS[t],
                legendgroup=t, showlegend=c == 1,
                line={"color": color, "width": width},
                hovertemplate="stated %{x:.0%}: %{y:.2%}<extra>" + t + "</extra>"),
                row=1, col=c)
            cur = d[d["level"] == level]
            fig.add_trace(go.Scatter(
                x=cur["level"] / 100, y=cur[key], mode="markers",
                showlegend=False, hoverinfo="skip",
                marker={"size": 9, "color": color, "line": {"color": C.BG, "width": 2}}),
                row=1, col=c)
    for c in (1, 2):
        fig.add_vline(x=level / 100, line={"color": C.INK3, "width": 1, "dash": "dot"},
                      row=1, col=c)
    C.style_fig(fig, 300, top=58, hovermode="closest")
    fig.update_layout(legend={"y": 1.14})
    fig.update_xaxes(tickformat=".0%", title_text="Stated coverage")
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    return fig


def _dial(mm: dict) -> None:
    C.section(
        "Pick a confidence level",
        "Intervals are recomputed live from the calibration scores and the "
        "held-out test predictions. A higher stated level means wider "
        "intervals: fewer false alarms, later confirmation.")
    level = st.slider("Stated coverage", 50, 99, 90, 1, format="%d%%",
                      key="t_level")
    sweep = _level_sweep()
    rows = []
    for t, name in _TARGETS.items():
        s = sweep[(sweep["target"] == t) & (sweep["level"] == level)].iloc[0]
        rows.append([name, C.pct(s["coverage"]), _f4(s["mean_width"]),
                     C.pct(s["false_alarm_rate"]), C.pct(s["confirmed_detection"])])
    C.table(["", "Measured coverage", "Mean width", "False alarms while healthy",
             "Degraded points confirmed"], rows)
    st.plotly_chart(_dial_fig(sweep, level), width="stretch", key="t_dial",
                    config=C.CHART_CONFIG)


def show() -> None:
    C.page_header(
        "Validation",
        "Every number on this page is measured on held-out data and read from "
        "the pipeline artifacts when the page loads.")
    mm = C.load_marine_metrics()
    em = C.load_energy_metrics()
    tab_m, tab_e, tab_d = st.tabs(["Marine", "Energy", "Confidence dial"])
    with tab_m:
        _marine(mm)
    with tab_e:
        _energy(em)
    with tab_d:
        _dial(mm)
    C.footer()
