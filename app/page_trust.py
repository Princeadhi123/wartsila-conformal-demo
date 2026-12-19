"""Page 4 — Validation: held-out evidence, calibration and a live confidence dial."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import common as C
import stats as S
from uaagent.alerts import interval_stats_at_level

_TARGETS = {"kMc": "Compressor kMc", "kMt": "HP turbine kMt"}
_LEVELS = list(range(50, 100))
_SPEED = "Speed-adaptive"   # the marine interval: wider where health is harder to see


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
            ("coverage_adaptive", "width_adaptive", _SPEED, C.BAND, 1.8),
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
                                        ("adaptive", _SPEED, C.BAND, 1.8)):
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


def _ci(lo: float, hi: float) -> str:
    nd = 2 if hi < 0.01 else 1    # one precision for both ends: 0.09%–0.78%
    return f"95% CI {C.pct(lo, nd)}–{C.pct(hi, nd)}"


def _count_ci(k: int, n: int, ci: tuple[float, float]) -> str:
    """'0.26% (3 of 1,133)' with its 95% interval underneath, for table cells."""
    return (f"{C.pct(k / n)} <small>({k} of {n:,})</small><br>"
            f'<small class="ua-dim">{_ci(*ci)}</small>')


def _summary(mm: dict, em: dict) -> None:
    """Three numbers above the tabs, each with its uncertainty."""
    h = S.marine_headline(mm)
    lo, hi = h["ratio_ci"]
    e = S.energy_coverage_steps(em)
    items = [
        (f"~{h['ratio']:.0f}×",
         "fewer false alarms on healthy test points than a conventional alarm: "
         f"{C.pct(h['ua_rate'])} ({h['ua_k']} of {h['n_healthy']:,}) against "
         f"{C.pct(h['naive_rate'])}. With so few events the 95% range is about "
         f"{lo:.0f}× to {hi:.0f}×."),
        (C.pct(h["coverage"]),
         f"of true values inside the stated {h['target_coverage']:.0%} band on "
         f"held-out test points ({_ci(*h['cov_ci'])}), in line with the target."),
    ]
    if e["adaptive"] is not None:
        steps = [f"calibrated once {C.pct(e['static'])}" if e["static"] is not None else "",
                 f"uncalibrated {C.pct(e['raw'], 0)}" if e["raw"] is not None else ""]
        steps = "; ".join(x for x in steps if x)
        items.append((C.pct(e["adaptive"]),
                      "long-run coverage of the drift-adaptive energy band, which "
                      "re-tunes itself to hold 90% on average"
                      + (f" ({steps})." if steps else ".")))
    C.stats(items)
    st.caption(
        "The 90% is an average over many cases, not a promise for each one, "
        "and it assumes the test data behave like the calibration data.")


def _matched(mm: dict) -> None:
    """Confirmed vs a conventional alarm moved to the same false-alarm rate."""
    test = C.load_marine_test()
    res = {t: S.matched_comparison(test, t, mm["thresholds"][t]) for t in _TARGETS}
    s = mm["targets"]["kMc"]["test"]
    prev_grid = s["n_degraded"] / (s["n_degraded"] + s["n_healthy"])
    cols = ("conventional", "moved", "confirmed")
    rows = []
    for t, name in _TARGETS.items():
        r = res[t]
        rows.append([f"{name}: false alarms while healthy",
                     *(C.pct(r[k]["false_alarm"]) for k in cols)])
        rows.append([f"{name}: degraded points detected",
                     *(C.pct(r[k]["detection"]) for k in cols)])
    kmc = res["kMc"]
    for prev in (0.05, 0.01):
        rows.append([f"Alerts that are real if {prev:.0%} of points were degraded "
                     "(compressor)",
                     *(C.pct(S.precision_at(prev, kmc[k]["detection"],
                                            kmc[k]["false_alarm"]), 0) for k in cols)])
    C.section(
        "Isn't this just a lower threshold?",
        "Partly, yes. Move the conventional alarm's threshold down until it makes "
        "as few false alarms as Confirmed, and it catches about as many degraded "
        "points. What the interval adds is a principled way to set that margin "
        "from a stated confidence, a margin that adapts to the operating state "
        "(wider at low speed, where health is harder to see), and the Watch tier "
        "for early warning.")
    C.table(["", "Conventional alarm", "Conventional, threshold moved to match",
             "Confirmed"], rows, emphasis_cols=(3,))
    st.caption(
        f"The moved threshold ({kmc['shift']:.4f} lower for the compressor) was "
        "picked in hindsight on the test data, so it is a best case for the "
        f"conventional alarm. The test grid is {prev_grid:.0%} degraded; in "
        "service far fewer points are, so the last two rows are closer to what "
        "an operator would see.")


def _marine(mm: dict) -> None:
    n = mm["n"]
    h = S.marine_headline(mm)
    C.section(
        "Alert quality on held-out data",
        f"{n['test']:,} test rows: a random fifth of the simulator grid, kept "
        "out of training and calibration. Each row is a combination of speed "
        "and health state the models never saw, although most of those health "
        "states appear in training at other speeds. The replay voyage's "
        f"{n['held_out_cells']} health states are held out at every speed. A "
        "conventional alarm fires when the point estimate is past the "
        "threshold; Confirmed needs the whole 90% interval past it.")
    cols = st.columns(2, gap="large")
    for col, (t, name) in zip(cols, _TARGETS.items()):
        s = mm["targets"][t]["test"]
        ht = S.marine_headline(mm, t)
        with col:
            st.markdown(f'<div class="ua-panel-h">{name}</div>', unsafe_allow_html=True)
            C.table(["", "Conventional alarm", "Uncertainty-aware"], [
                ["False alarms while healthy",
                 _count_ci(ht["naive_k"], ht["n_healthy"], ht["naive_ci"]),
                 _count_ci(ht["ua_k"], ht["n_healthy"], ht["ua_ci"])],
                ["Precision", C.pct(s["naive_precision"]), C.pct(s["ua_precision"])],
                ["Degraded points detected", C.pct(s["naive_detection_rate"]),
                 C.pct(s["ua_confirmed_rate_when_degraded"])],
                ["Degraded points on watch or confirmed", "–",
                 C.pct(s["ua_watch_or_confirmed_when_degraded"])],
                ["Healthy points on watch", "–", C.pct(s["ua_watch_rate_when_healthy"])],
            ], emphasis_cols=(2,))
    C.note(
        "The trade-off, stated plainly: when the plant is healthy the "
        "conventional alarm is wrong about 1 time in "
        f"{1 / h['naive_rate']:.0f}, and a confirmed alert rarely is "
        f"({h['ua_k']} times in {h['n_healthy']:,}). The price is that confirmed "
        "alerts come later and cover fewer degraded points. The watch tier "
        "keeps the early warning and asks the operator to gather evidence "
        "rather than act.")

    _matched(mm)

    C.section("Interval quality")
    rows = []
    for t, name in _TARGETS.items():
        s = mm["targets"][t]["test"]
        rows.append([name, _f4(s["rmse"]), C.pct(s["coverage_split"]),
                     C.pct(s["coverage_adaptive"]), _f4(s["mean_width_split"]),
                     _f4(s["mean_width_adaptive"])])
    C.table(["", "RMSE", "Coverage, constant width", "Coverage, speed-adaptive",
             "Mean width, constant", "Mean width, speed-adaptive"],
            rows, emphasis_cols=(3, 5))

    worst = min(((r["coverage_adaptive"], r["v"], name)
                  for t, name in _TARGETS.items()
                  for r in mm["targets"][t]["test"]["by_speed"]))
    C.section(
        "Coverage by ship speed",
        "Constant-width intervals under-cover at 3 kn, where the plant's "
        "health is hardest to observe; the speed-adaptive interval widens there "
        "and holds the stated level. It does not hold it at every speed: the "
        f"lowest is {C.pct(worst[0])} for {worst[2]} at "
        f"{worst[1]:.0f} kn. The 90% is an average over all test rows, not a "
        "promise for each speed.")
    st.plotly_chart(_speed_fig(mm), width="stretch", key="t_speed",
                    config=C.CHART_CONFIG)

    C.section("Calibration across confidence levels")
    st.plotly_chart(_calib_fig(mm), width="stretch", key="t_calib",
                    config=C.CHART_CONFIG)

    voy = C.load_marine_voyage()
    wash = S.wash_hour(voy)
    C.section(
        "Alert episodes on the replay voyage",
        f"Alerts raised after {mm['persist']} flagged hours in a row, over "
        f"{len(voy):,} hours"
        + (f", with a compressor wash at hour {wash}." if wash is not None else "."))
    rows, em_rows, uppers = [], [], []
    for t, name in _TARGETS.items():
        ep = mm["targets"][t]["voyage"]["episodes"]
        burden = S.alert_burden(voy, t, mm["thresholds"][t])
        uppers.append((name, burden["healthy_hours"], burden["upper_if_zero"]))
        for label, key, bkey in (("Conventional alarm", "naive", "conventional"),
                                 ("Watch", "ua_watch", "watch"),
                                 ("Confirmed", "ua_confirmed", "confirmed")):
            e = ep[key]
            if key == "ua_confirmed":
                em_rows.append(len(rows))
            rows.append([name if key == "naive" else "", label, e["n_raises"],
                         e["n_false_raises"], f"{burden[bkey]['per_1000']:.1f}",
                         _num(e["first_true_raise"]),
                         _num(e["detection_delay_steps"])])
    C.table(["Target", "Feed", "Raises", "Raised while healthy",
             "Per 1,000 healthy hours", "First true raise, hour", "Delay, hours"],
            rows, align="llrrrrr", emphasis_rows=tuple(em_rows))
    name, hours, upper = uppers[0]
    st.caption(
        "Watch raises while the plant is still healthy are the intended early "
        f"warning: they ask for evidence, not action. Zero in {hours} healthy "
        f"hours ({name}) only says the rate is probably below {upper:.1f} per "
        "1,000 hours. The replay steps one hour at a time, so it cannot show "
        "alert rates per 10 minutes, the unit alarm-management guidance uses.")


# ---------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------

def _monthly_fig(em: dict) -> go.Figure:
    bm = pd.DataFrame(em["by_month"])
    x = pd.to_datetime(bm["month"])
    fig = go.Figure()
    for col, name, color, width, dash in (
        ("coverage_raw", "Uncalibrated", C.INK3, 1.2, "dot"),
        ("coverage_static", "Static conformal", C.INK2, 1.3, "solid"),
        ("coverage_aci", "Drift-adaptive", C.BAND, 1.8, "solid"),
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
        name="Static conformal", line={"color": C.INK2, "width": 1.4},
        marker={"size": 7, "color": C.INK2, "line": {"color": C.BG, "width": 1.5}},
        hovertemplate="stated %{x:.0%}: %{y:.1%}<extra></extra>"))
    C.style_fig(fig, 320, hovermode="closest")
    fig.update_xaxes(range=[0.48, 0.97], tickformat=".0%", title_text="Stated coverage")
    fig.update_yaxes(range=[0.48, 0.97], tickformat=".0%", title_text="Measured coverage")
    return fig


def _energy(em: dict) -> None:
    cov, wid = em["coverage"], em["mean_width_mw"]
    acc = em["accuracy"]
    miss, weeks = em.get("misses", {}), em.get("weekly_coverage", {})
    bound = em.get("aci_long_run_bound_pp")
    C.section(
        "Three steps to a band that holds",
        f"{em['n']['test']:,} hourly forecasts from January 2019 to September "
        "2020, after training on 2015 to 2017 and calibrating on 2018. Model "
        f"error is {acc['mae_model']:,.0f} MW MAE against "
        f"{acc['mae_persistence']:,.0f} MW for persistence. The drift-adaptive "
        "band's long-run 90% is close to guaranteed by its update rule"
        + (f" (within ±{bound:.1f} points over this many hours)" if bound else "")
        + ", so the real test is local: weeks and months.")

    def sides(k):
        m = miss.get(k)
        return f"{C.pct(m['below'])} / {C.pct(m['above'])}" if m else "–"

    def wk(k, f):
        w = weeks.get(k)
        return f(w) if w else "–"

    rows = []
    for label, k, ck, wk_key in (
            ("Uncalibrated quantile model", "raw", "raw_quantile_regression", "raw_quantile_regression"),
            ("Static conformal, calibrated on 2018", "static", "cqr_static", "cqr_static"),
            ("Drift-adaptive conformal", "adaptive", "cqr_aci", "cqr_aci")):
        rows.append([label, C.pct(cov[ck]), sides(k), _mw(wid[wk_key]),
                     wk(k, lambda w: C.pct(w["min"])),
                     wk(k, lambda w: f"{w['weeks_below_85pct']} of {w['weeks']}")])
    C.table(["Method", "Coverage", "Misses below / above", "Mean width, MW",
             "Worst week", "Weeks below 85%"], rows, emphasis_rows=(2,))
    st.caption(
        "The drift-adaptive band moves its lower and upper edges separately, "
        "each aiming to miss 1 hour in 20, and learns from an outcome only "
        f"{em.get('feedback_delay_h', 5)} hours after the forecast, when the "
        "actual load would be published.")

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
    r = em["reserve"]
    ra = em.get("reserve_alert")
    al = em["alerts"]
    if ra:
        w, c = ra["test"]["watch"], ra["test"]["confirmed"]
        lede = (
            "The event: load above committed capacity (median forecast plus "
            f"the fixed {r['static_reserve_mw']:,.0f} MW reserve), which happened "
            f"in {C.pct(ra['base_rate_test'])} of test hours. The alert estimates "
            "that chance from the forecast's spread, the time of day and recent "
            "shortfalls; it was fitted and its thresholds set on 2018 only. "
            f"In Watch hours load ran short {C.pct(w['precision'])} of the time, "
            f"about {w['lift']:.1f}× the usual rate, but Watch caught only "
            f"{C.pct(w['recall'], 0)} of all shortfall hours.")
        if c["precision"] is not None and c["precision"] <= w["precision"]:
            lede += " Confirmed is not yet sharper than Watch on this data."
        C.section("Does the shortfall alert predict shortfalls?", lede)
        rows = []
        for label, ev, flag in (("Shortfall risk: Watch", w, "risk_watch"),
                                ("Shortfall risk: Confirmed", c, "risk_confirmed")):
            rows.append([label, C.pct(ev["share_of_hours"]), C.pct(ev["precision"]),
                         C.pct(ev["shortfall_rate_when_not_flagged"]),
                         C.pct(ev["recall"], 0), f"{al[flag]['raises_per_week']:.1f}"])
        u = al["uncertainty_high"]
        rows.append(["Uncertain forecast", C.pct(u["share_of_hours"]),
                     C.pct(u["fixed_rule_shortfall_rate_when_flagged"]),
                     C.pct(u["fixed_rule_shortfall_rate_when_not_flagged"]),
                     C.pct(u["share_of_fixed_rule_shortfalls_flagged"], 0),
                     f"{u['raises_per_week']:.1f}"])
        C.table(["Flag", "Share of hours", "Ran short, flagged", "Ran short, otherwise",
                 "Shortfall hours caught", "Alerts per week"], rows, emphasis_cols=(2,))
        prev = ra.get("previous_definition", {}).get("own_event_test")
        if prev:
            st.caption(
                "The earlier rule, \"the 95% bound needs more than "
                f"{ra['previous_definition']['reference_mw']:,.0f} MW of reserve\", "
                "did not predict its own event: load passed that level in "
                f"{C.pct(prev['precision'], 2)} of flagged hours against "
                f"{C.pct(prev['shortfall_rate_when_not_flagged'], 2)} of the others.")

    C.section("Reserve policies, as measured")
    rows = []
    for label, key in (("Fixed reserve", "fixed_rule"),
                       ("Recommended: 95% upper bound − median", "conformal_dynamic"),
                       ("Fixed reserve tuned in hindsight to the same shortfall rate",
                        "fixed_rule_matched_to_dynamic_shortfall")):
        d = r[key]
        rows.append([label, _mw(d["mean_reserve_mw"]), C.pct(d["shortfall_frequency"]),
                     _mw(d["mean_shortfall_mw_when_short"]), _mw(d["p99_shortfall_mw"]),
                     _mw(d["max_shortfall_mw"])])
    C.table(["Policy", "Mean reserve, MW", "Hours short", "Mean shortfall, MW",
             "99th percentile shortfall, MW", "Largest shortfall, MW"],
            rows, emphasis_rows=(1,))
    # the source series holds runs where the "actual" load repeats one value
    if "flat" in et:
        flat = et["flat"].astype(bool)
    else:
        run = (et["y"] != et["y"].shift()).cumsum()
        flat = et.groupby(run)["y"].transform("size") >= 4
    if flat.any() and flat[et["shortfall_static"].idxmax()]:
        worst = et.loc[et["shortfall_static"].idxmax()]
        st.caption(
            "The largest shortfalls fall on "
            f"{worst['target_time']:%d %B %Y}, inside {int(flat.sum())} hours "
            "where the source data repeats one load value, most likely a "
            "gap in the data rather than a real event. Leaving those hours "
            "out, the largest shortfall is "
            f"{_mw(et.loc[~flat, 'shortfall_static'].max())} MW for the fixed "
            f"reserve and {_mw(et.loc[~flat, 'shortfall_dynamic'].max())} MW for "
            "the recommended one.")
    C.note(
        "An honest reading: on this public dataset the recommended reserve keeps "
        "the stated risk level and cuts the 99th-percentile shortfall, but holds "
        "more reserve on average than a fixed reserve tuned in hindsight. Without "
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
    fig.update_yaxes(tickformat=".0%", rangemode="tozero", row=1, col=1)
    # false-alarm rates sit between 0% and a few %: whole-percent ticks repeat
    fig.update_yaxes(tickformat=".1~%", rangemode="tozero", nticks=5, row=1, col=2)
    return fig


def _dial(mm: dict) -> None:
    C.section(
        "Pick a confidence level",
        "Speed-adaptive intervals are recomputed live from the calibration "
        "scores and the held-out test predictions. A higher stated level means "
        "wider intervals: fewer false alarms, later confirmation.")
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
    _summary(mm, em)
    tab_m, tab_e, tab_d = st.tabs(["Marine", "Energy", "Confidence dial"])
    with tab_m:
        _marine(mm)
    with tab_e:
        _energy(em)
    with tab_d:
        _dial(mm)
    C.footer()
