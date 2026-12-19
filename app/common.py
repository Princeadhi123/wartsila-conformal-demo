"""Shared loaders, design tokens and renderers for the Streamlit demo app.

Visual language: a high-performance-HMI palette. Surfaces and text are quiet
greys; colour is spent only on states that need attention (amber = watch,
red = confirmed) and on the uncertainty band, the one thing this demo is
about. Orange is the brand accent for controls only.
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (SRC, ROOT / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from uaagent.agent import (                              # noqa: E402
    KIND_LABEL,
    MODE_LABEL,  # noqa: F401 (re-exported for the pages)
    LLMClient,
    explain,
    format_value,
)
from uaagent.alerts import (                              # noqa: E402
    energy_alerts,
    marine_alerts,
    marine_naive_alerts,
)
from uaagent.rag import KnowledgeBase                     # noqa: E402
from uaagent.routing import MODE_DESCRIPTIONS, operator_load  # noqa: E402,F401 (re-exported)

ART = ROOT / "artifacts"

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------

BG = "#0C1722"          # page
SURFACE = "#111F2C"     # raised surfaces, widgets
LINE = "#1E2E3D"        # hairlines, gridlines
INK = "#E7EDF3"         # primary text
INK2 = "#93A4B5"        # secondary text, axes, de-emphasised series
INK3 = "#778A9D"        # tertiary marks (>= 4.5:1 on BG for text)
BAND = "#4C9BE8"        # the estimate and its uncertainty band
# 38% fill plus 1-px edges in the band colour: the edge clears WCAG 1.4.11
# (6.2:1 on BG) so the band survives a washed-out projector.
BAND_FILL = "rgba(76, 155, 232, 0.38)"
BAND_EDGE = {"color": BAND, "width": 1}
BAND_LIGHT = "#8DBFF0"
WATCH = "#F2A93B"       # status: watch (gather evidence)
ALARM = "#EF5350"       # status: confirmed / failure
OK = "#3DD68C"          # status: normal
ACCENT = "#FF7A1A"      # brand accent: controls only
FONT = "Barlow, sans-serif"
FONT_NARROW = "Barlow Semi Condensed, Barlow, sans-serif"

COLORS = {
    "accent": ACCENT, "confirmed": ALARM, "watch": WATCH, "healthy": OK,
    "band": BAND_FILL, "band_line": BAND, "band_light": BAND_LIGHT,
    "muted": INK2, "ink": INK, "ink3": INK3, "line": LINE, "bg": BG,
    "surface": SURFACE,
}
CHART_CONFIG = {"scrollZoom": False, "displayModeBar": False}

FOOTER = (
    "Research demo by the University of Turku on public datasets: the UCI "
    "naval propulsion simulator and Open Power System Data (Finland). "
    "Knowledge-base documents are synthetic; no Wärtsilä data is used."
)

_STATE_COLOR = {"confirmed": ALARM, "watch": WATCH, "normal": OK}
_STATE_WORD = {"confirmed": "Confirmed", "watch": "Watch", "normal": "Normal"}


# ---------------------------------------------------------------------------
# Cached data access
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_marine_voyage() -> pd.DataFrame:
    return pd.read_csv(ART / "marine_voyage.csv")


@st.cache_data(show_spinner=False)
def load_marine_test() -> pd.DataFrame:
    return pd.read_csv(ART / "marine_test.csv")


@st.cache_data(show_spinner=False)
def load_marine_metrics() -> dict:
    return json.loads((ART / "marine_metrics.json").read_text())


@st.cache_data(show_spinner=False)
def load_energy_test() -> pd.DataFrame:
    return pd.read_csv(ART / "energy_test.csv", parse_dates=["decision_time", "target_time"])


@st.cache_data(show_spinner=False)
def load_energy_metrics() -> dict:
    return json.loads((ART / "energy_metrics.json").read_text())


@st.cache_data(show_spinner=False)
def load_cal_scores() -> dict:
    npz = np.load(ART / "marine_cal_scores.npz")
    return {k: npz[k] for k in npz.files}


@st.cache_data(show_spinner=False)
def load_noise_metrics() -> dict:
    return json.loads((ART / "noise_metrics.json").read_text())


@st.cache_data(show_spinner=False)
def load_noise_voyage() -> pd.DataFrame:
    return pd.read_csv(ART / "noise_marine_voyage.csv")


@st.cache_data(show_spinner=False)
def load_noise_fault() -> pd.DataFrame:
    return pd.read_csv(ART / "noise_energy_fault.csv", parse_dates=["date"])


@st.cache_resource(show_spinner=False)
def load_kb() -> KnowledgeBase:
    return KnowledgeBase(ROOT / "kb")


@st.cache_data(show_spinner=False)
def get_marine_alerts() -> list[dict]:
    return marine_alerts(load_marine_voyage(), load_marine_metrics())


@st.cache_data(show_spinner=False)
def get_naive_alerts() -> list[dict]:
    return marine_naive_alerts(load_marine_voyage(), load_marine_metrics())


def get_energy_alerts(df: pd.DataFrame) -> list[dict]:
    return energy_alerts(df, load_energy_metrics())


_LLM_SECRET_KEYS = ("UAA_LLM_BASE_URL", "UAA_LLM_MODEL",
                    "UAA_LLM_API_KEY", "AITTA_KEY")


def _llm_secret_overrides() -> dict:
    """Optional LLM config from root-level st.secrets keys.

    A missing or unreadable secrets file yields no overrides; secrets are
    never copied into os.environ (env vars still win inside from_env).
    """
    try:
        secrets = st.secrets
        return {k: str(secrets[k]) for k in _LLM_SECRET_KEYS if k in secrets}
    except Exception:
        return {}


def get_llm_client() -> "LLMClient | None":
    """The configured advisory LLM client, or None when unconfigured.

    Resolved on every rerun — cheap file reads — so token rotation or
    endpoint changes take effect without restarting the app.
    """
    return LLMClient.from_env(overrides=_llm_secret_overrides())


@st.cache_data(show_spinner=False, ttl=300)
def explain_cached(alert: dict, mode: str, llm_base_url: str = "",
                   llm_model: str = "", _llm: "LLMClient | None" = None):
    """Explain one alert; results are cached for 5 minutes.

    The endpoint and model participate in the cache key so a model change
    never replays another backend's advisory; the client itself (_llm) is
    excluded from hashing. Fallbacks are cached for the same TTL.
    """
    return explain(alert, load_kb(), mode=mode, llm=_llm)


# ---------------------------------------------------------------------------
# Global styling
# ---------------------------------------------------------------------------

_CSS = f"""
:root {{ --ua-ink:{INK}; --ua-ink2:{INK2}; --ua-ink3:{INK3}; --ua-line:{LINE};
  --ua-band:{BAND}; --ua-surface:{SURFACE}; --ua-bg:{BG}; }}
[data-testid="stDecoration"] {{ display:none; }}
[data-testid="stHeader"] {{ background:{BG}; border-bottom:1px solid {LINE}; }}
[data-testid="stMainBlockContainer"] {{ max-width:1380px; padding-top:4.25rem;
  padding-bottom:3rem; padding-left:2.5rem; padding-right:2.5rem; }}
[data-testid="stHeaderActionElements"] {{ display:none; }}
h1 {{ letter-spacing:-0.01em; padding-bottom:0.25rem !important; }}
h2, h3, h4 {{ letter-spacing:-0.005em; }}
[data-testid="stMarkdownContainer"] p {{ line-height:1.55; }}
[data-testid="stCaptionContainer"] {{ color:{INK2}; }}
[data-testid="stExpander"] details {{ border-color:{LINE}; border-radius:6px; }}
[data-testid="stExpander"] summary {{ color:{INK2}; }}
[data-testid="stMetricValue"] {{ font-family:{FONT_NARROW}; font-weight:500;
  font-variant-numeric:tabular-nums; }}
[data-testid="stMetricLabel"] p {{ color:{INK2}; }}
[data-baseweb="tab-list"] {{ gap:1.75rem; }}
[data-baseweb="tab"] p {{ font-size:0.95rem; }}
[data-testid="stTabs"] [data-baseweb="tab-border"] {{ background:{LINE}; }}
[data-testid="stPopoverBody"] {{ min-width:300px; }}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {{ color:{INK3}; }}
[data-testid="stAlertContainer"] {{ border-radius:6px; }}
code {{ font-size:0.8em; }}

.ua-lede {{ color:{INK2}; font-size:1.0625rem; max-width:72ch; margin:-0.35rem 0 1.25rem; }}
.ua-prose {{ max-width:72ch; }}
.ua-muted {{ color:{INK2}; }}
.ua-dim {{ color:{INK3}; }}
.ua-num {{ font-variant-numeric:tabular-nums; }}
.ua-kicker {{ color:{INK2}; font-size:0.875rem; margin:0 0 0.35rem; }}

/* instrument-style readouts */
.ua-ros {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(150px, 1fr));
  border-top:1px solid {LINE}; border-bottom:1px solid {LINE}; margin:0.25rem 0 0.5rem; }}
.ua-ros.wide {{ grid-template-columns:repeat(auto-fill, minmax(200px, 1fr)); }}
.ua-ro {{ padding:0.55rem 1rem 0.6rem 0; min-width:0; }}
.ua-ro-l {{ color:{INK2}; font-size:0.8125rem; line-height:1.3; white-space:nowrap;
  overflow:hidden; text-overflow:ellipsis; }}
.ua-ro-v {{ font-family:{FONT_NARROW}; font-size:1.25rem; font-weight:500; line-height:1.35;
  color:{INK}; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
  font-variant-numeric:tabular-nums; }}
.ua-ro-v small {{ font-family:{FONT}; font-size:0.8125rem; color:{INK2}; font-weight:400; }}
.ua-mk {{ display:inline-block; vertical-align:-1px; margin-right:0.35rem; }}

/* evidence figures */
.ua-stats {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr));
  gap:1.5rem 2rem; margin:0.5rem 0 2rem; }}
.ua-stat {{ border-top:1px solid {LINE}; padding-top:0.75rem; }}
.ua-stat-v {{ font-family:{FONT_NARROW}; font-size:2.25rem; font-weight:600; line-height:1.1;
  color:{INK}; }}
.ua-stat-l {{ color:{INK2}; font-size:0.9375rem; line-height:1.45; margin-top:0.35rem; max-width:34ch; }}

/* steps (a real sequence) */
.ua-steps {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr));
  gap:1.5rem 2rem; margin-bottom:2rem; }}
.ua-step {{ border-top:1px solid {LINE}; padding-top:0.75rem; }}
.ua-step-n {{ font-family:{FONT_NARROW}; color:{INK3}; font-size:0.9375rem; }}
.ua-step-t {{ font-family:{FONT_NARROW}; font-size:1.125rem; font-weight:600; margin:0.1rem 0 0.35rem; }}
.ua-step-b {{ color:{INK2}; line-height:1.5; }}
.ua-step-p {{ color:{INK3}; font-size:0.875rem; margin-top:0.6rem; }}

/* alert feed: state | what and value | when */
.ua-feed {{ margin:0.15rem 0 0.75rem; }}
.ua-row {{ display:grid; grid-template-columns:6.1rem 1fr auto; column-gap:0.6rem;
  align-items:baseline; padding:0.45rem 0; border-bottom:1px solid {LINE}; font-size:0.875rem; }}
.ua-row .s {{ white-space:nowrap; }}
.ua-row .k {{ color:{INK}; }}
.ua-row .v {{ display:block; color:{INK2}; font-size:0.8125rem; margin-top:0.1rem;
  font-variant-numeric:tabular-nums; }}
.ua-row .t {{ color:{INK2}; font-variant-numeric:tabular-nums; white-space:nowrap; text-align:right; }}
.ua-tag {{ color:{INK2}; border:1px solid {LINE}; border-radius:4px; padding:0 0.35rem;
  font-size:0.75rem; margin-left:0.35rem; white-space:nowrap; }}
.ua-tag.bad {{ color:{ALARM}; border-color:rgba(239, 83, 80, 0.45); }}
.ua-tag.good {{ color:{OK}; border-color:rgba(61, 214, 140, 0.4); }}
.ua-panel-h {{ font-family:{FONT_NARROW}; font-weight:600; font-size:1rem; margin:0.1rem 0 0.15rem; }}
.ua-panel-s {{ color:{INK2}; font-size:0.8125rem; margin:0 0 0.35rem; }}
.ua-panel-m {{ font-family:{FONT}; font-weight:400; font-size:0.875rem; color:{INK2}; }}
.ua-sep {{ border-top:1px solid {LINE}; padding-top:0.9rem; margin-top:0.6rem; }}

/* advisory */
.ua-confidence {{ background:rgba(76, 155, 232, 0.10); border-left:2px solid {BAND};
  padding:0.6rem 0.9rem; border-radius:0 6px 6px 0; line-height:1.5; margin:0.25rem 0 0.5rem; }}
.ua-label {{ color:{INK2}; font-size:0.8125rem; margin:0.6rem 0 0.1rem; }}

/* minimal tables (selectors outrank Streamlit's markdown table rules) */
.stMarkdown table.ua-table {{ width:100%; border-collapse:collapse; border:none;
  font-size:0.9rem; margin:0.25rem 0 0.75rem; }}
.stMarkdown table.ua-table tr {{ background:transparent; border:none; }}
.stMarkdown table.ua-table th, .stMarkdown table.ua-table td {{ border:none;
  border-bottom:1px solid {LINE}; padding:0.45rem 1rem 0.45rem 0; background:transparent; }}
.stMarkdown table.ua-table th {{ color:{INK2}; font-weight:500; text-align:left;
  font-size:0.8125rem; vertical-align:bottom; line-height:1.3; }}
.stMarkdown table.ua-table td {{ vertical-align:top; color:#C9D4DE; line-height:1.45; }}
.stMarkdown table.ua-table th:last-child, .stMarkdown table.ua-table td:last-child {{ padding-right:0; }}
.stMarkdown table.ua-table .r {{ text-align:right; font-variant-numeric:tabular-nums; }}
.stMarkdown table.ua-table td:first-child {{ color:{INK}; }}
.stMarkdown table.ua-table tr.em td {{ color:{INK}; font-weight:500; }}
.stMarkdown table.ua-table td.em {{ color:{INK}; font-weight:600; }}

.ua-list {{ padding-left:1.1rem; margin:0.1rem 0 0.5rem; max-width:62ch; }}
.ua-list li {{ margin:0 0 0.45rem; line-height:1.5; }}
.ua-list li::marker {{ color:{INK3}; }}
.ua-contact {{ border-top:1px solid {LINE}; margin-top:2rem; padding-top:1rem; }}

.ua-note {{ border-left:2px solid {LINE}; padding:0.15rem 0 0.15rem 0.9rem; color:{INK2};
  max-width:80ch; margin:0.5rem 0 1rem; line-height:1.55; }}
.ua-footer {{ color:{INK3}; font-size:0.8125rem; border-top:1px solid {LINE};
  padding-top:0.9rem; margin-top:2.5rem; max-width:none; }}

/* primary buttons: dark text on the orange accent (7:1 instead of 2.6:1) */
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primary"] p,
button[data-testid="stBaseButton-primary"] span {{ color:{BG} !important; }}
button[data-testid="stBaseButton-primary"]:focus-visible {{
  box-shadow:0 0 0 2px {BG}, 0 0 0 4px {INK} !important; }}

/* replay-speed controls (keys ending in _speed_sel): label inline, left */
[class*="speed_sel"] [data-testid="stButtonGroup"] {{ display:flex; flex-direction:row;
  align-items:center; gap:0.5rem; }}
[class*="speed_sel"] [data-testid="stWidgetLabel"] {{ margin:0; min-height:0; }}
[class*="speed_sel"] [data-testid="stWidgetLabel"] p {{ color:{INK2}; font-size:0.875rem;
  white-space:nowrap; }}

/* glossary: one click away on every page, pinned to the header bar */
.st-key-ua_glossary {{ position:fixed; top:0.6rem; right:4rem; z-index:999991;
  width:auto !important; }}
.st-key-ua_glossary button {{ min-height:2.1rem; padding:0.15rem 0.7rem; }}
.ua-gloss dt {{ color:{INK}; font-weight:600; margin-top:0.55rem; }}
.ua-gloss dd {{ color:{INK2}; margin:0.1rem 0 0; line-height:1.45; font-size:0.9rem; }}

/* one-line "what to notice" callout above a live chart */
.ua-notice {{ border-left:2px solid {BAND}; padding:0.3rem 0 0.3rem 0.8rem; color:{INK};
  line-height:1.45; margin:0.1rem 0 0.4rem; min-height:2.1rem; font-size:0.95rem; }}
.ua-notice .l {{ color:{INK2}; margin-right:0.4rem; }}

/* advisory body: plain HTML, never model-written markdown */
.ua-adv-h {{ font-family:{FONT_NARROW}; font-size:1.25rem; font-weight:600; line-height:1.3;
  color:{INK}; margin:0.15rem 0 0.45rem; }}
.ua-tier {{ line-height:1.5; margin:0 0 0.5rem; color:{INK}; }}
.ua-tier b {{ font-weight:600; }}
.ua-adv-list {{ padding-left:1.15rem; margin:0.1rem 0 0.5rem; }}
.ua-adv-list li {{ margin:0 0 0.35rem; line-height:1.5; }}
.ua-adv-list li::marker {{ color:{INK2}; }}
.ua-src {{ color:{INK2}; border:1px solid {LINE}; border-radius:4px; padding:0 0.3rem;
  font-size:0.75rem; margin-left:0.3rem; white-space:nowrap; font-variant-numeric:tabular-nums; }}
.ua-switch {{ color:{INK}; font-weight:500; }}
"""


def inject_global_css() -> None:
    st.html(f"<style>{_CSS}</style>")


# ---------------------------------------------------------------------------
# Small HTML components
# ---------------------------------------------------------------------------

def esc(text) -> str:
    return html.escape(str(text), quote=True)


def marker(kind: str, size: int = 10) -> str:
    """Inline SVG state marker; shape carries meaning without colour.

    confirmed: filled diamond · watch: open diamond · normal: dot ·
    alarm: grey triangle (conventional point-estimate alarm).
    """
    s = size
    if kind == "confirmed":
        body = f'<path d="M{s/2} 0.8 {s-0.8} {s/2} {s/2} {s-0.8} 0.8 {s/2}Z" fill="{ALARM}"/>'
    elif kind == "watch":
        body = (f'<path d="M{s/2} 1.4 {s-1.4} {s/2} {s/2} {s-1.4} 1.4 {s/2}Z" fill="none" '
                f'stroke="{WATCH}" stroke-width="1.8"/>')
    elif kind == "alarm":
        body = f'<path d="M{s/2} 1 {s-0.6} {s-1} 0.6 {s-1}Z" fill="{INK2}"/>'
    elif kind == "alarm_false":
        body = (f'<path d="M{s/2} 1.8 {s-1.4} {s-1.4} 1.4 {s-1.4}Z" fill="none" '
                f'stroke="{INK2}" stroke-width="1.6"/>')
    else:
        body = f'<circle cx="{s/2}" cy="{s/2}" r="{s/2-1.2}" fill="{OK}"/>'
    return (f'<svg class="ua-mk" width="{s}" height="{s}" viewBox="0 0 {s} {s}" '
            f'aria-hidden="true">{body}</svg>')


def state_html(state: str, word: str | None = None) -> str:
    """Marker + sentence-case word: state never relies on colour alone."""
    return f'{marker(state)}{word or _STATE_WORD.get(state, state.title())}'


def page_header(title: str, lede: str | None = None) -> None:
    st.title(title, anchor=False)
    if lede:
        st.markdown(f'<p class="ua-lede">{lede}</p>', unsafe_allow_html=True)


def section(title: str, lede: str | None = None) -> None:
    st.subheader(title, anchor=False)
    if lede:
        st.markdown(f'<p class="ua-lede" style="margin-top:-0.5rem">{lede}</p>',
                    unsafe_allow_html=True)


def readouts(items: list[tuple]) -> str:
    """Instrument-style label/value cells. items: (label, value_html[, tooltip])."""
    cells = []
    for it in items:
        label, value = it[0], it[1]
        tip = f' title="{esc(it[2])}"' if len(it) > 2 and it[2] else ""
        cells.append(f'<div class="ua-ro"{tip}><div class="ua-ro-l">{label}</div>'
                     f'<div class="ua-ro-v">{value}</div></div>')
    return f'<div class="ua-ros">{"".join(cells)}</div>'


def stats(items: list[tuple[str, str]]) -> None:
    """Evidence figures: (value, sentence) pairs, no boxes."""
    cells = "".join(f'<div class="ua-stat"><div class="ua-stat-v">{v}</div>'
                    f'<div class="ua-stat-l">{lab}</div></div>' for v, lab in items)
    st.markdown(f'<div class="ua-stats">{cells}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="ua-note">{text}</div>', unsafe_allow_html=True)


def table(columns: list[str], rows: list[list], *, align: str | None = None,
          emphasis_rows: tuple[int, ...] = (), emphasis_cols: tuple[int, ...] = ()) -> None:
    """Minimal static table: hairline rows, right-aligned tabular numbers.

    align: one character per column, 'l' or 'r' (default: first l, rest r).
    """
    align = align or ("l" + "r" * (len(columns) - 1))
    head = "".join(f'<th class="{"r" if a == "r" else ""}">{c}</th>'
                   for c, a in zip(columns, align))
    body = []
    for i, row in enumerate(rows):
        tds = "".join(
            f'<td class="{" ".join(x for x in ("r" if a == "r" else "", "em" if j in emphasis_cols else "") if x)}">'
            f'{cell}</td>'
            for j, (cell, a) in enumerate(zip(row, align)))
        body.append(f'<tr class="{"em" if i in emphasis_rows else ""}">{tds}</tr>')
    st.markdown(f'<table class="ua-table"><thead><tr>{head}</tr></thead>'
                f'<tbody>{"".join(body)}</tbody></table>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown(f'<div class="ua-footer">{FOOTER}</div>', unsafe_allow_html=True)


def pct(x, nd: int | None = None) -> str:
    """Percentage with sensible precision; '–' for missing values."""
    if x is None or (isinstance(x, float) and x != x):
        return "–"
    if nd is None:
        nd = 1 if abs(x) >= 0.005 else 2
    return f"{x * 100:.{nd}f}%"


# ---------------------------------------------------------------------------
# Plotly styling
# ---------------------------------------------------------------------------

def style_fig(fig: go.Figure, height: int, *, legend: bool = True,
              top: int | None = None, bottom: int = 8,
              hovermode: str | bool = "x unified") -> go.Figure:
    """Quiet chart chrome: hairline y-grid, no x-grid, small grey ticks."""
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 16, "t": top if top is not None else (34 if legend else 10),
                "b": bottom},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT, "size": 14, "color": INK2},
        hoverlabel={"bgcolor": SURFACE, "bordercolor": LINE,
                    "font": {"family": FONT, "size": 14, "color": INK}},
        hovermode=hovermode,
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0,
                "xanchor": "left", "font": {"size": 13.5, "color": INK2},
                "bgcolor": "rgba(0,0,0,0)", "itemclick": False,
                "itemdoubleclick": False, "traceorder": "normal"},
    )
    # chart text >= 13 px: readable on a meeting-room screen
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor=LINE,
                     ticks="", tickfont={"size": 13, "color": INK2},
                     title_font={"size": 13.5, "color": INK2})
    fig.update_yaxes(showgrid=True, gridcolor=LINE, gridwidth=1, zeroline=False,
                     showline=False, ticks="", tickfont={"size": 13, "color": INK2},
                     title_font={"size": 13.5, "color": INK2})
    return fig


def ref_line(fig: go.Figure, y: float, text: str, *, row=None, col=None,
             position: str = "top right") -> None:
    """Reference line (threshold, target): dashed secondary ink, named at the end."""
    kw = {} if row is None else {"row": row, "col": col}
    fig.add_hline(y=y, line={"color": INK2, "width": 1.25, "dash": "dash"},
                  annotation={"text": text, "font": {"size": 13, "color": INK2},
                              "bgcolor": "rgba(12, 23, 34, 0.75)"},
                  annotation_position=position, layer="below", **kw)


def marker_style(kind: str, size: int = 11) -> dict:
    """Plotly marker spec matching the HTML markers (2px surface ring)."""
    ring = {"color": BG, "width": 1.5}
    if kind == "confirmed":
        return {"symbol": "diamond", "size": size, "color": ALARM, "line": ring}
    if kind == "watch":
        return {"symbol": "diamond-open", "size": size, "color": WATCH,
                "line": {"color": WATCH, "width": 2}}
    if kind == "alarm_false":
        # a conventional alarm the simulator truth shows was false: hollow
        return {"symbol": "triangle-up-open", "size": size, "color": INK2,
                "line": {"color": INK2, "width": 2}}
    return {"symbol": "triangle-up", "size": size, "color": INK2, "line": ring}


# ---------------------------------------------------------------------------
# Live-replay layout stability
# ---------------------------------------------------------------------------

# status-strip readout counts per keyed container; the strip is a CSS grid of
# fixed-height, non-wrapping cells (auto-fill, 150px minimum), so its height
# depends only on the container width - reserve exactly that height.
_STATUS_ITEMS = {"m_replay_status": 7, "e_replay_status": 8}
_RO_COL_PX, _RO_ROW_REM = 150, 3.55


def reserve_replay_status_space() -> None:
    rules = []
    for key, n in _STATUS_ITEMS.items():
        rules.append(f".st-key-{key}{{container-type:inline-size;}}")
        rules.append(f".st-key-{key} > div:nth-child(1){{min-height:{_RO_ROW_REM + 0.8:.2f}rem;}}")
        for cols in range(n - 1, 0, -1):
            rows = -(-n // cols)
            width = (cols + 1) * _RO_COL_PX - 1
            rules.append(
                f"@container (max-width:{width}px)"
                f"{{.st-key-{key} > div:nth-child(1)"
                f"{{min-height:{rows * _RO_ROW_REM + 0.8:.2f}rem;}}}}")
    st.html("<style>" + "".join(rules) + "</style>")


def reserve_chart_space(heights: dict[str, int]) -> None:
    st.html(
        "<style>" + "".join(
            f".st-key-{key}{{min-height:{h}px;}}"
            for key, h in heights.items())
        + "</style>"
    )


# ---------------------------------------------------------------------------
# Alert feeds and advisory
# ---------------------------------------------------------------------------

def render_confidence(text: str) -> None:
    st.markdown(f'<div class="ua-confidence">{safe_html(text)}</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Query parameters
# ---------------------------------------------------------------------------

def qp_int(name: str, lo: int, hi: int) -> int | None:
    """Integer query parameter clamped to [lo, hi].

    Returns None when the parameter is absent or unreadable ("abc", "nan",
    "inf"); "3.5" rounds, "-5" and "1e9" clamp. A malformed deep link must
    never raise in front of an audience.
    """
    try:
        raw = st.query_params.get(name)
    except Exception:
        return None
    if raw is None:
        return None
    try:
        v = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return int(max(lo, min(hi, round(v))))


# ---------------------------------------------------------------------------
# Text safety: model-written text is shown as plain text, never as markdown
# ---------------------------------------------------------------------------

_MD_DEF = re.compile(r"^\s*\[[^\]]+\]:\s*\S+.*$", re.M)
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\s*(?:\([^)]*\)|\[[^\]]*\])")
_MD_LINK = re.compile(r"\[([^\]]*)\]\s*(?:\([^)]*\)|\[[^\]]*\])")
_AUTOLINK = re.compile(r"<[a-z][a-z0-9+.-]*:[^>\s]*>", re.I)
_BARE_URL = re.compile(
    r"(?:\b[a-z][a-z0-9+.-]*://|\bwww\.|\b(?:data|javascript|vbscript):)\S+",
    re.I)


def plain_text(text) -> str:
    """Strip markdown images and links (keeping link text), autolinks and
    bare URLs, and fold whitespace so the text cannot leave an HTML block."""
    s = str(text)
    s = _MD_DEF.sub("", s)
    s = _MD_IMAGE.sub("", s)
    s = _MD_LINK.sub(r"\1", s)
    s = _AUTOLINK.sub("", s)
    s = _BARE_URL.sub("(link removed)", s)
    return re.sub(r"\s+", " ", s).strip()


def safe_html(text) -> str:
    return esc(plain_text(text))


# ---------------------------------------------------------------------------
# Alert wording: plain-language tiers with an expected response
# ---------------------------------------------------------------------------

# marine alerts carry a HEALTH coefficient (1 = as new), so name it as one
HEALTH_LABEL = {"compressor_decay": "Compressor health",
                "turbine_decay": "Turbine health"}

_TIER_RESPONSE = {
    ("marine", "watch", None): (
        "Keep an eye on it. Compare the redundant readings over the next "
        "hours; no intervention yet."),
    ("marine", "confirmed", "compressor_decay"): (
        "Plan a compressor wash at the next convenient stop."),
    ("marine", "confirmed", "turbine_decay"): (
        "Plan a turbine inspection at the next convenient stop."),
    ("marine", "confirmed", None): (
        "Plan an inspection at the next convenient stop."),
    ("energy", "watch", "forecast_uncertainty_high"): (
        "Keep an eye on it. Treat this forecast with extra care; no action "
        "yet."),
    ("energy", "watch", None): (
        "Keep the reserve plan; check the next forecast."),
    ("energy", "confirmed", "forecast_uncertainty_high"): (
        "Plan conservatively until the forecast settles."),
    ("energy", "confirmed", None): (
        "Consider committing extra fast-start capacity."),
}
LOW_SPEED_RESPONSE = ("Hard to judge at this speed: the interval is wide. "
                      "Check again at higher speed; no intervention yet.")
ADVISORY_ONLY = {
    "marine": "Advisory only: the ship's own alarm system stays in charge.",
    "energy": "Advisory only: the control room's own systems stay in charge.",
}


# one name per energy flag across the app
_KIND_DISPLAY = {"forecast_uncertainty_high": "Uncertain forecast"}


def alert_kind_label(a: dict) -> str:
    kind = a.get("kind", "")
    if a.get("domain", "marine") == "marine" and kind in HEALTH_LABEL:
        return HEALTH_LABEL[kind]
    return _KIND_DISPLAY.get(kind) or KIND_LABEL.get(kind, kind)


def low_speed_watch(a: dict) -> bool:
    """True when a marine Watch fires only because the interval is wide.

    With the interval at its typical width around the same estimate, the
    lower edge would stay above the threshold: the plant is hard to observe
    at this speed rather than shown to be degrading.
    """
    if a.get("domain") != "marine" or a.get("state") != "watch":
        return False
    ctx = a.get("context") or {}
    w, t = ctx.get("interval_width"), ctx.get("typical_width")
    try:
        if not w or not t or w <= t:
            return False
        est, lo = float(a["estimate"]), float(a["lo"])
        return est - (est - lo) * t / w > float(a["threshold"])
    except (KeyError, TypeError, ValueError):
        return False


def tier_response(a: dict) -> str:
    """The short expected response shown with every alert."""
    if low_speed_watch(a):
        return LOW_SPEED_RESPONSE
    d, s, k = a.get("domain", "marine"), a.get("state", "watch"), a.get("kind")
    return (_TIER_RESPONSE.get((d, s, k)) or _TIER_RESPONSE.get((d, s, None))
            or _TIER_RESPONSE[("marine", "watch", None)])


def tier_html(a: dict) -> str:
    state = a.get("state", "watch")
    word = _STATE_WORD.get(state, str(state).title())
    return (f'<div class="ua-tier">{marker(state)}<b>{word}.</b> '
            f'{esc(tier_response(a))}</div>')


# ---------------------------------------------------------------------------
# Advisory
# ---------------------------------------------------------------------------

def _offline_explanation(alert: dict, mode: str):
    """The deterministic composer's advisory; never contacts an LLM."""
    from uaagent import agent as A
    fn = getattr(A, "explain_offline", None)
    if callable(fn):
        return fn(alert, load_kb(), mode=mode)
    try:
        import inspect
        if "use_llm" in inspect.signature(A.explain).parameters:
            return A.explain(alert, load_kb(), mode=mode, use_llm=False)
    except (TypeError, ValueError):
        pass
    try:
        caps = A._MODE_CAPS.get(mode, A._MODE_CAPS["standard"])
        pool = A._retrieve_pool(alert, load_kb(), mode)
        sources = A._select_sources(pool, caps[2],
                                    ensure_log=(mode == "deep_dive"))
        return A._explain_offline(alert, sources, pool, mode,
                                  A._confidence_statement(alert))
    except AttributeError:
        return explain(alert, load_kb(), mode=mode, llm=None)


@st.cache_data(show_spinner=False)
def explain_offline_cached(alert: dict, mode: str):
    return _offline_explanation(alert, mode)


def text_provenance(ex) -> str:
    """'Text: deterministic composer' or 'Text: LLM (<model>)'."""
    src = getattr(ex, "text_source", None)
    gen = str(getattr(ex, "generator", "") or "")
    label = str(src or gen)
    if "llm" not in label.lower():
        return "Text: deterministic composer"
    model = ""
    if gen.lower().startswith("llm:"):
        model = gen.split(":", 1)[1]
    elif ":" in label:
        model = label.split(":", 1)[1]
    model = plain_text(model)
    return f"Text: LLM ({model})" if model else "Text: LLM"


def _llm_paused(llm) -> bool:
    """True while the agent's circuit breaker holds the endpoint closed."""
    from uaagent import agent as A
    fn = getattr(A, "llm_paused", None)
    try:
        return bool(fn(llm)) if callable(fn) else False
    except Exception:
        return False


def _ask_llm(flag: str) -> None:
    st.session_state[flag] = True


def render_advisory(alert: dict, mode: str, *, allow_llm: bool = False,
                    key: str = "adv") -> None:
    """Render the advisory for one alert.

    The deterministic composer's advisory appears at once. A configured LLM
    is asked only when allow_llm is True (pass it while the replay is
    paused) and the user clicks "Ask LLM", so a live replay never waits on
    a model. Every piece of text is rendered as escaped plain text.
    """
    ex = explain_offline_cached(alert, mode)
    llm = get_llm_client() if allow_llm else None
    flag = f"{key}_llm_{alert.get('id', '')}_{mode}"
    if llm is not None and st.session_state.get(flag):
        with st.spinner("Asking the LLM…"):
            ex = explain_cached(
                alert, mode,
                llm_base_url=llm.base_url, llm_model=llm.model, _llm=llm)
    st.markdown(
        f'<div class="ua-adv-h">{safe_html(ex.headline)}</div>'
        f'{tier_html(alert)}', unsafe_allow_html=True)
    if ex.fallback_reason:
        waited = (f" after {ex.llm_latency_seconds:.1f} s"
                  if ex.llm_latency_seconds is not None else "")
        st.warning(
            f"Configured LLM advisory unavailable ({plain_text(ex.fallback_reason)})"
            f"{waited} — showing the deterministic offline advisory instead."
        )
    render_confidence(ex.confidence_statement)
    parts = []
    if ex.actions:
        items = "".join(
            f'<li>{safe_html(a.get("text", ""))}'
            + "".join(f'<span class="ua-src">{safe_html(s)}</span>'
                      for s in a.get("source_ids", []))
            + "</li>" for a in ex.actions)
        parts.append('<div class="ua-label">Recommended actions</div>'
                     f'<ol class="ua-adv-list">{items}</ol>')
    if ex.why:
        why = ex.why if isinstance(ex.why, (list, tuple)) else [ex.why]
        items = "".join(f"<li>{safe_html(w)}</li>" for w in why)
        parts.append('<div class="ua-label">Why</div>'
                     f'<ul class="ua-adv-list">{items}</ul>')
    if parts:
        st.markdown("".join(parts), unsafe_allow_html=True)
    with st.expander(f"Sources ({len(ex.sources)})", expanded=False):
        for h in ex.sources:
            st.markdown(
                f'<div><b>{safe_html(h.doc_id)}</b> {safe_html(h.title)}, '
                f'<i>{safe_html(h.section)}</i> ({safe_html(h.doc_type)}, '
                f'score {h.score:.2f})</div>', unsafe_allow_html=True)
            st.caption(plain_text(h.text[:600]))
    caption = (f"{text_provenance(ex)} · Numbers: computed, not generated. "
               f"{ADVISORY_ONLY.get(alert.get('domain'), ADVISORY_ONLY['marine'])}")
    if ex.llm_latency_seconds is not None:
        caption += (f" LLM request {ex.llm_latency_seconds:.1f} s "
                    "(original request; cached results reuse this timing).")
    st.caption(caption)
    if llm is not None and not st.session_state.get(flag):
        paused = _llm_paused(llm)
        st.button("Ask LLM", key=f"{flag}_btn", icon=":material/chat:",
                  on_click=_ask_llm, args=(flag,), disabled=paused,
                  help=("The language model failed repeatedly and is paused "
                        "for a few minutes." if paused else
                        "Reword this advisory with the configured language "
                        "model. Numbers and tiers stay computed."))


# ---------------------------------------------------------------------------
# Alert feeds
# ---------------------------------------------------------------------------

def _short_time(a: dict) -> str:
    if a["domain"] == "energy":
        try:
            return pd.Timestamp(str(a["t"]).replace(" UTC", "")).strftime("%d %b %H:%M")
        except ValueError:
            return str(a["t"])
    return f"Hour {a['step']}"


def ua_alert_label(a: dict) -> str:
    """One-line option label: when · tier · what and value."""
    d = a["domain"]
    state = _STATE_WORD.get(a.get("state"), str(a.get("state", "")).title())
    est = format_value(a["estimate"], d)
    if d == "marine" and a.get("kind") in HEALTH_LABEL:
        return (f"{_short_time(a)} · {state} · {HEALTH_LABEL[a['kind']]} "
                f"{est} (1 = as new)")
    kind = alert_kind_label(a)
    lo, hi = format_value(a["lo"], d), format_value(a["hi"], d)
    unit = f" {a['unit']}" if a["unit"] else ""
    return f"{_short_time(a)} · {state} · {kind} · {est} [{lo}, {hi}]{unit}"


def _ua_row(a: dict) -> str:
    d = a["domain"]
    kind = alert_kind_label(a)
    unit = f" {a['unit']}" if a["unit"] else ""
    val = (f'{format_value(a["estimate"], d)} '
           f'[{format_value(a["lo"], d)}, {format_value(a["hi"], d)}]{unit}')
    return (f'<div class="ua-row"><span class="s">{state_html(a["state"])}</span>'
            f'<span><span class="k">{esc(kind)}</span><span class="v">{val}</span></span>'
            f'<span class="t">{esc(_short_time(a))}</span></div>')


def _shown_alerts(alerts: list[dict], step: int, max_items: int) -> list[dict]:
    return [a for a in alerts if a["step"] <= step][::-1][:max_items]


def ua_feed_html(alerts: list[dict], step: int, max_items: int = 8,
                 empty: str = "No alerts yet.") -> str:
    """The alert feed as HTML (newest first), or the empty-state line."""
    shown = _shown_alerts(alerts, step, max_items)
    if not shown:
        return f'<p class="ua-panel-s">{esc(empty)}</p>'

    return '<div class="ua-feed">' + "".join(_ua_row(a) for a in shown) + "</div>"


def select_ua_alert(alerts: list[dict], step: int, key: str,
                    max_items: int = 8, *, label: str = "Advisory for",
                    label_visibility: str = "visible") -> dict | None:
    """Selector for the advisory's alert; None before the first alert.

    Defaults to the latest alert; a manual pick survives until the next new
    alert arrives, then the selection snaps back to the newest.
    """
    shown = _shown_alerts(alerts, step, max_items)
    if not shown:
        return None
    latest = shown[0]["id"]
    if st.session_state.get(f"{key}_latest") != latest:
        st.session_state[f"{key}_latest"] = latest
        st.session_state[key] = 0
    if st.session_state.get(key, 0) not in range(len(shown)):
        st.session_state[key] = 0
    sel = st.selectbox(
        label,
        options=list(range(len(shown))),
        format_func=lambda i: ua_alert_label(shown[i]),
        key=key, label_visibility=label_visibility,
    )
    return shown[sel]


def render_ua_feed(alerts: list[dict], step: int, key: str,
                   max_items: int = 8,
                   empty: str = "No alerts yet.") -> dict | None:
    """UA alert feed; returns the alert selected for the advisory."""
    st.markdown(ua_feed_html(alerts, step, max_items, empty),
                unsafe_allow_html=True)
    return select_ua_alert(alerts, step, key, max_items)


def render_naive_feed(naive: list[dict], step: int, show_truth: bool,
                      max_items: int = 4) -> None:
    shown = [a for a in naive if a["step"] <= step][::-1]
    if not shown:
        st.markdown('<p class="ua-panel-s">No conventional alarms yet.</p>',
                    unsafe_allow_html=True)
        return
    rows = []
    for a in shown[:max_items]:
        kind = HEALTH_LABEL.get(a["kind"], KIND_LABEL.get(a["kind"], a["kind"]))
        tag, mk = "", "alarm"
        if show_truth:
            if a["is_false"]:
                tag, mk = '<span class="ua-tag bad">false alarm</span>', "alarm_false"
            else:
                tag = '<span class="ua-tag good">true</span>'
        rows.append(
            f'<div class="ua-row"><span class="s">{marker(mk)}Alarm</span>'
            f'<span><span class="k">{esc(kind)}</span><span class="v">'
            f'{a["estimate"]:.3f}, threshold {a["threshold"]}{tag}</span></span>'
            f'<span class="t">Hour {a["step"]}</span></div>')
    st.markdown('<div class="ua-feed">' + "".join(rows) + "</div>",
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Advisory-mode router with hysteresis
# ---------------------------------------------------------------------------

_MODE_LEVEL = {"deep_dive": 0, "standard": 1, "focus": 2}
_MODE_ENTER = {"standard": 0.25, "focus": 0.6}   # routing.operator_load
MODE_DEADBAND = 0.1
MODE_MIN_DWELL_HOURS = 24


def route_mode(score: float, raw_mode: str, prev_mode: str | None,
               hours_in_mode: float,
               min_dwell: float = MODE_MIN_DWELL_HOURS) -> str:
    """Advisory mode with hysteresis.

    Escalation to a terser mode happens at once. Stepping down waits until
    the current mode has held for min_dwell hours and the load has fallen
    MODE_DEADBAND below the threshold that raised it, so the mode does not
    flip every tick.
    """
    if prev_mode not in _MODE_LEVEL or raw_mode not in _MODE_LEVEL:
        return raw_mode
    if _MODE_LEVEL[raw_mode] >= _MODE_LEVEL[prev_mode]:
        return raw_mode
    if hours_in_mode < min_dwell:
        return prev_mode
    if score >= _MODE_ENTER.get(prev_mode, 0.0) - MODE_DEADBAND:
        return prev_mode
    return raw_mode


# ---------------------------------------------------------------------------
# Glossary
# ---------------------------------------------------------------------------

GLOSSARY = [
    ("Health coefficient (kMc, kMt)",
     "How healthy the compressor (kMc) or HP turbine (kMt) is: 1 = as new, "
     "lower = more worn or fouled."),
    ("90% interval (band)",
     "The shaded range where the true value is expected in about 9 of 10 "
     "hours."),
    ("Coverage",
     "How often the true value actually fell inside the interval. The target "
     "is 90%."),
    ("Conformal prediction",
     "A way to size the interval from the model's past errors, so the stated "
     "90% holds on data like the calibration data."),
    ("CQR",
     "Conformalized quantile regression: conformal prediction on top of a "
     "model that already predicts a low and a high value."),
    ("Drift-adaptive (ACI)",
     "Adaptive conformal inference: the interval widens after recent misses "
     "and narrows after recent hits, so coverage holds as conditions drift."),
    ("Watch",
     "Marine: the interval reaches the threshold; keep an eye on it, no "
     "intervention yet. Energy: about twice the usual chance that load "
     "exceeds committed capacity; keep the reserve plan."),
    ("Confirmed",
     "Marine: the whole interval is past the threshold; plan an inspection or "
     "wash at the next convenient stop. Energy: about three times the usual "
     "chance; consider committing extra fast-start capacity."),
    ("Conventional alarm",
     "Fires when the single best estimate crosses the threshold, ignoring how "
     "uncertain it is."),
    ("Operator load and advisory mode",
     "A 0–1 score from the number of active and new alerts. It sets the "
     "advisory's length: Focus when busy, Standard, or Deep dive with time "
     "to read."),
    ("Fuel penalty",
     "Extra fuel cost per day implied by the two health intervals at the "
     "current speed and the fuel price in Settings. Illustrative; not "
     "modelled below 9 kn, where the simulator runs a different control "
     "regime."),
    ("Residual load",
     "Electricity demand minus wind power: what the other plants must "
     "cover."),
    ("Committed capacity",
     "The median forecast plus a fixed reserve ({reserve} in this demo): "
     "the capacity planned for that hour."),
    ("Uncertain forecast",
     "Energy flag: the forecast interval is unusually wide, so plan with "
     "extra care."),
]


def glossary() -> None:
    """Glossary popover pinned to the header bar, one click away."""
    try:
        reserve = (f"{float(load_energy_metrics()['reserve']['static_reserve_mw']):,.0f}"
                   " MW")
    except Exception:
        reserve = "a fixed amount"
    with st.container(key="ua_glossary"):
        with st.popover("Glossary", icon=":material/menu_book:"):
            st.markdown(
                '<dl class="ua-gloss">' + "".join(
                    f"<dt>{esc(t)}</dt><dd>{esc(d.replace('{reserve}', reserve))}</dd>"
                    for t, d in GLOSSARY)
                + "</dl>", unsafe_allow_html=True)
