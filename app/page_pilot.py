"""Page 6 — Pilot proposal."""
from __future__ import annotations

import streamlit as st

import common as C

# A real sequence: one phase per project year.
_PHASES = [
    ("Year 1", "Ideation and data mapping",
     "Pick one subsystem where alert fatigue hurts, such as engine telemetry "
     "or hybrid grid balancing. Map the data, label a small set of historical "
     "events and agree the decisions the agent should support."),
    ("Year 2", "Prototyping on CSC and LUMI",
     "Train calibrated multi-model ensembles for that subsystem on academic "
     "HPC, so no production environment is touched. Evaluate offline against "
     "the held-out history."),
    ("Year 3", "Validation in a simulated operator environment",
     "Replay realistic operations with operators in the loop. Measure "
     "decision speed and accuracy with and without calibrated uncertainty and "
     "grounded advisories, then transfer the method."),
]

_COMPARISON = [
    ("Prediction data",
     "Public naval-propulsion simulator (UCI condition-based maintenance set)",
     "Historical operational data under NDA"),
    ("Energy data",
     "Open Power System Data, Finnish residual load",
     "Real balancing and telemetry feeds"),
    ("Data quality",
     "Synthetic noise, sensor drift and frozen feeds (Noise stress test page)",
     "The faults the fleet actually sees, labelled from maintenance records"),
    ("Knowledge base",
     "Synthetic documents written from general engineering practice",
     "Real manuals, procedures and maintenance logs"),
    ("Advisory generator",
     "Deterministic extractive composer, with an optional LLM endpoint",
     "An evaluated LLM ensemble under the same grounding contract"),
    ("Evaluation",
     "Replayed voyage and replayed grid, no operator",
     "Shadow-mode evaluation with operators"),
]

_NEEDS = [
    "One historical dataset for the chosen subsystem: telemetry, alarms or "
    "dispatch logs.",
    "A domain contact who can sanity-check findings, a few hours a month.",
    "An NDA. The university has a standard template ready.",
]

_QUESTIONS = [
    "Which subsystem suffers most from alert fatigue today?",
    "What alert precision would operators actually trust?",
    "Where do remote-operations engineers lose the most time right now?",
]


def _list(items: list[str]) -> str:
    return "<ul class='ua-list'>" + "".join(f"<li>{C.esc(i)}</li>" for i in items) + "</ul>"


def show() -> None:
    C.page_header(
        "Pilot proposal",
        "Uncertainty-aware AI decision agents for real-time marine and energy "
        "operations: from this public-data prototype to a scoped three-year "
        "pilot.")

    steps = "".join(
        f'<div class="ua-step"><div class="ua-step-n">{C.esc(n)}</div>'
        f'<div class="ua-step-t">{C.esc(t)}</div>'
        f'<div class="ua-step-b">{C.esc(b)}</div></div>'
        for n, t, b in _PHASES)
    st.markdown(f'<div class="ua-steps">{steps}</div>', unsafe_allow_html=True)

    C.section("This demo and a pilot")
    C.table(["", "In this demo", "In a pilot"],
            [[a, C.esc(b), C.esc(c)] for a, b, c in _COMPARISON],
            align="lll")

    left, right = st.columns(2, gap="large")
    with left:
        C.section("What we would need")
        st.markdown(_list(_NEEDS), unsafe_allow_html=True)
    with right:
        C.section("Questions for today")
        st.markdown(_list(_QUESTIONS), unsafe_allow_html=True)

    st.markdown(
        '<div class="ua-contact"><div class="ua-step-t">Prince Das Adhikary</div>'
        '<div class="ua-step-b">Doctoral Researcher, Turku Research Institute for '
        'Learning Analytics, University of Turku</div></div>',
        unsafe_allow_html=True)
    C.footer()
