"""Shared loaders, design tokens and renderers for the Streamlit demo app.

Visual language: a high-performance-HMI palette. Surfaces and text are quiet
greys; colour is spent only on states that need attention (amber = watch,
red = confirmed) and on the uncertainty band, the one thing this demo is
about. Orange is the brand accent for controls only.
"""
from __future__ import annotations

import html
import json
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
    MODE_LABEL,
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
from uaagent.routing import MODE_DESCRIPTIONS, operator_load  # noqa: E402

ART = ROOT / "artifacts"

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------

BG = "#0C1722"          # page
SURFACE = "#111F2C"     # raised surfaces, widgets
LINE = "#1E2E3D"        # hairlines, gridlines
INK = "#E7EDF3"         # primary text
INK2 = "#93A4B5"        # secondary text, axes, de-emphasised series
INK3 = "#6B7D8F"        # tertiary marks
BAND = "#4C9BE8"        # the estimate and its uncertainty band
BAND_FILL = "rgba(76, 155, 232, 0.20)"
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
[data-testid="stMainBlockContainer"] {{ max-width:1380px; padding-top:4.75rem;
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
.ua-sep {{ border-top:1px solid {LINE}; padding-top:0.9rem; margin-top:0.6rem; }}

/* advisory */
.ua-confidence {{ background:rgba(76, 155, 232, 0.10); border-left:2px solid {BAND};
  padding:0.6rem 0.9rem; border-radius:0 6px 6px 0; line-height:1.5; margin:0.25rem 0 0.75rem; }}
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
        font={"family": FONT, "size": 13, "color": INK2},
        hoverlabel={"bgcolor": SURFACE, "bordercolor": LINE,
                    "font": {"family": FONT, "size": 13, "color": INK}},
        hovermode=hovermode,
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0,
                "xanchor": "left", "font": {"size": 12.5, "color": INK2},
                "bgcolor": "rgba(0,0,0,0)", "itemclick": False,
                "itemdoubleclick": False, "traceorder": "normal"},
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor=LINE,
                     ticks="", tickfont={"size": 12, "color": INK2},
                     title_font={"size": 12.5, "color": INK2})
    fig.update_yaxes(showgrid=True, gridcolor=LINE, gridwidth=1, zeroline=False,
                     showline=False, ticks="", tickfont={"size": 12, "color": INK2},
                     title_font={"size": 12.5, "color": INK2})
    return fig


def ref_line(fig: go.Figure, y: float, text: str, *, row=None, col=None,
             position: str = "top right") -> None:
    """Reference line (threshold, target): dashed secondary ink, named at the end."""
    kw = {} if row is None else {"row": row, "col": col}
    fig.add_hline(y=y, line={"color": INK2, "width": 1.25, "dash": "dash"},
                  annotation={"text": text, "font": {"size": 12, "color": INK2},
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
    st.markdown(f'<div class="ua-confidence">{esc(text)}</div>',
                unsafe_allow_html=True)


def render_advisory(alert: dict, mode: str) -> None:
    """Render a full Explanation for one alert."""
    llm = get_llm_client()
    ex = explain_cached(
        alert, mode,
        llm_base_url=llm.base_url if llm else "",
        llm_model=llm.model if llm else "",
        _llm=llm,
    )
    st.markdown(f"#### {ex.headline}")
    if ex.fallback_reason:
        waited = (f" after {ex.llm_latency_seconds:.1f} s"
                  if ex.llm_latency_seconds is not None else "")
        st.warning(
            f"Configured LLM advisory unavailable ({ex.fallback_reason})"
            f"{waited} — showing the deterministic offline advisory instead."
        )
    render_confidence(ex.confidence_statement)
    if ex.why:
        st.markdown('<div class="ua-label">Why</div>', unsafe_allow_html=True)
        st.markdown("\n".join(f"- {w}" for w in ex.why))
    if ex.actions:
        st.markdown('<div class="ua-label">Recommended actions</div>',
                    unsafe_allow_html=True)
        st.markdown("\n".join(
            f"{i}. {a['text']} `{', '.join(a['source_ids'])}`"
            for i, a in enumerate(ex.actions, 1)))
    with st.expander(f"Sources ({len(ex.sources)})", expanded=False):
        for h in ex.sources:
            st.markdown(
                f"**{h.doc_id}** {h.title}, *{h.section}* "
                f"({h.doc_type}, score {h.score:.2f})"
            )
            st.caption(h.text[:600])
    caption = (
        f"Generator: {ex.generator} · Mode: "
        f"{MODE_LABEL.get(ex.mode, ex.mode)}"
    )
    if ex.llm_latency_seconds is not None:
        caption += (
            f" · LLM request {ex.llm_latency_seconds:.1f} s "
            "(original request; cached results reuse this timing)"
        )
    st.caption(caption)


def _short_time(a: dict) -> str:
    if a["domain"] == "energy":
        try:
            return pd.Timestamp(str(a["t"]).replace(" UTC", "")).strftime("%d %b %H:%M")
        except ValueError:
            return str(a["t"])
    return f"Hour {a['step']}"


def ua_alert_label(a: dict) -> str:
    kind = KIND_LABEL.get(a["kind"], a["kind"])
    d = a["domain"]
    est = format_value(a["estimate"], d)
    lo, hi = format_value(a["lo"], d), format_value(a["hi"], d)
    unit = f" {a['unit']}" if a["unit"] else ""
    return f"{_short_time(a)} · {kind} · {est} [{lo}, {hi}]{unit}"


def _ua_row(a: dict) -> str:
    d = a["domain"]
    kind = KIND_LABEL.get(a["kind"], a["kind"])
    unit = f" {a['unit']}" if a["unit"] else ""
    val = (f'{format_value(a["estimate"], d)} '
           f'[{format_value(a["lo"], d)}, {format_value(a["hi"], d)}]{unit}')
    return (f'<div class="ua-row"><span class="s">{state_html(a["state"])}</span>'
            f'<span><span class="k">{esc(kind)}</span><span class="v">{val}</span></span>'
            f'<span class="t">{esc(_short_time(a))}</span></div>')


def render_ua_feed(alerts: list[dict], step: int, key: str,
                   max_items: int = 8) -> dict | None:
    """UA alert feed; returns the alert selected for the advisory."""
    shown = [a for a in alerts if a["step"] <= step][::-1][:max_items]
    if not shown:
        st.markdown('<p class="ua-panel-s">No alerts yet. The agent raises a '
                    'watch when the interval reaches the threshold.</p>',
                    unsafe_allow_html=True)
        return None
    st.markdown('<div class="ua-feed">' + "".join(_ua_row(a) for a in shown) + "</div>",
                unsafe_allow_html=True)
    # Default to the latest alert; a manual pick survives until the next new
    # alert arrives, then the selection snaps back to the newest.
    latest = shown[0]["id"]
    if st.session_state.get(f"{key}_latest") != latest:
        st.session_state[f"{key}_latest"] = latest
        st.session_state[key] = 0
    sel = st.selectbox(
        "Advisory for",
        options=list(range(len(shown))),
        format_func=lambda i: ua_alert_label(shown[i]),
        key=key,
    )
    return shown[sel]


def render_naive_feed(naive: list[dict], step: int, show_truth: bool,
                      max_items: int = 4) -> None:
    shown = [a for a in naive if a["step"] <= step][::-1]
    if not shown:
        st.markdown('<p class="ua-panel-s">No conventional alarms yet.</p>',
                    unsafe_allow_html=True)
        return
    rows = []
    for a in shown[:max_items]:
        kind = KIND_LABEL.get(a["kind"], a["kind"])
        tag = ""
        if show_truth:
            tag = ('<span class="ua-tag bad">false alarm</span>' if a["is_false"]
                   else '<span class="ua-tag good">true</span>')
        rows.append(
            f'<div class="ua-row"><span class="s">{marker("alarm")}Alarm</span>'
            f'<span><span class="k">{esc(kind)}</span><span class="v">'
            f'{a["estimate"]:.3f}, threshold {a["threshold"]}{tag}</span></span>'
            f'<span class="t">Hour {a["step"]}</span></div>')
    st.markdown('<div class="ua-feed">' + "".join(rows) + "</div>",
                unsafe_allow_html=True)
