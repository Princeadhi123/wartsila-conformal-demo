"""Page 6 — Pilot proposal."""
from __future__ import annotations

import streamlit as st

import common as C

_NOT_AFFILIATED = ("Independent university research demo on public data. "
                   "Not a Wärtsilä product or service.")

# A real sequence: scoping first, then one phase per remaining period.
_PHASES = [
    ("Months 1–6", "Scoping",
     "Pick one subsystem where alert fatigue hurts, such as the turbocharger "
     "and charge-air path. Map telemetry, alarm logs and work orders, and "
     "agree the decisions to support and the success criteria below."),
    ("Months 7–24", "Prototype on historical data",
     "Train calibrated models on academic computing (CSC and LUMI), so no "
     "production system is touched. Replay the alert logic against past "
     "alarm logs and maintenance-confirmed events."),
    ("Year 3", "Shadow-mode trial and simulator validation",
     "Run read-only beside the existing alarm system: it never acts or "
     "alarms on its own. In parallel, test it with engineers in a simulator, "
     "for example Aboa Mare's full-mission engine-room simulator in Turku, "
     "including cases where the agent is wrong."),
]

_CRITERIA = [
    "False raises per 1,000 healthy hours, below today's alarm system at equal "
    "or better detection.",
    "Detection lead time against maintenance-confirmed events.",
    "Coverage of the 90% band in each operating regime, not only on average.",
    "Operator trust and workload in a simulator study with about 16–24 "
    "engineers.",
]

_COMPARISON = [
    ("Prediction data",
     "Public naval-propulsion simulator (UCI condition-based maintenance set)",
     "Historical engine telemetry under NDA"),
    ("Labels",
     "Simulator ground truth",
     "Alarm and event logs, maintenance work orders, post-wash checks"),
    ("Energy data",
     "Open Power System Data, Finnish residual load, 2015–2020",
     "Current balancing and plant telemetry feeds"),
    ("Who decides",
     "A generic operator",
     "Marine: engine-room or remote-operations engineers. Energy: a "
     "balance-responsible party or plant operator committing fast-start units, "
     "not the grid operator"),
    ("Knowledge base",
     "Synthetic documents written from general engineering practice",
     "Real manuals, procedures and maintenance logs"),
    ("Advisory generator",
     "Deterministic extractive composer, with an optional LLM endpoint",
     "An evaluated LLM ensemble under the same grounding contract"),
    ("Evaluation",
     "Replayed voyage and replayed grid, no operator",
     "Shadow mode beside the existing alarms, plus a simulator study"),
]

_NEEDS = [
    "Telemetry for one subsystem, a year or more.",
    "Alarm and event logs, and maintenance work orders: these are the labels.",
    "A domain contact who can sanity-check findings, a few hours a month.",
    "An NDA. The university has a standard template ready.",
]

_TERMS = [
    ("Funding", "A Business Finland co-research or co-innovation project. "
     "EDE3, Wärtsilä's co-research project on engine safety, is a precedent."),
    ("IP", "Research results stay publishable; the company partner gets "
     "first-refusal rights to use them, under Business Finland's rules."),
    ("Data", "Stays under NDA on agreed infrastructure. Only aggregate results "
     "are published."),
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
        "From this public-data prototype to a scoped three-year pilot: "
        "calibrated triage that feeds existing expert services, not another "
        "detector competing with them.")
    st.caption(_NOT_AFFILIATED)

    steps = "".join(
        f'<div class="ua-step"><div class="ua-step-n">{C.esc(n)}</div>'
        f'<div class="ua-step-t">{C.esc(t)}</div>'
        f'<div class="ua-step-b">{C.esc(b)}</div></div>'
        for n, t, b in _PHASES)
    st.markdown(f'<div class="ua-steps">{steps}</div>', unsafe_allow_html=True)

    left, right = st.columns(2, gap="large")
    with left:
        C.section("How we would measure success")
        st.markdown(_list(_CRITERIA), unsafe_allow_html=True)
    with right:
        C.section("What we would need")
        st.markdown(_list(_NEEDS), unsafe_allow_html=True)

    C.section("This demo and a pilot")
    C.table(["", "In this demo", "In a pilot"],
            [[a, C.esc(b), C.esc(c)] for a, b, c in _COMPARISON],
            align="lll")

    left, right = st.columns(2, gap="large")
    with left:
        C.section("Funding, IP and data")
        st.markdown(
            "<ul class='ua-list'>" + "".join(
                f"<li><b>{C.esc(k)}.</b> {C.esc(v)}</li>" for k, v in _TERMS)
            + "</ul>", unsafe_allow_html=True)
    with right:
        C.section("Questions for today")
        st.markdown(_list(_QUESTIONS), unsafe_allow_html=True)

    C.note(
        "The agent's role is triage: it ranks alerts from any detector by the "
        "strength of the evidence and explains them, so experts review fewer "
        "low-value flags. It complements existing expert services; it does "
        "not replace the experts or the existing alarm system.")

    st.markdown(
        '<div class="ua-contact"><div class="ua-step-t">Prince Das Adhikary</div>'
        '<div class="ua-step-b">Doctoral Researcher, Turku Research Institute for '
        'Learning Analytics, University of Turku</div></div>',
        unsafe_allow_html=True)
    C.footer()
