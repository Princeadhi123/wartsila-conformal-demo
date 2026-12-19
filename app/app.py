"""Uncertainty-Aware Decision Agent — demo app (streamlit run app/app.py)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st

st.set_page_config(
    page_title="Uncertainty-Aware Decision Agent",
    layout="wide",
    initial_sidebar_state="collapsed",
)

import common as C      # noqa: E402
import page_energy      # noqa: E402
import page_marine      # noqa: E402
import page_noise       # noqa: E402
import page_overview    # noqa: E402
import page_pilot       # noqa: E402
import page_trust       # noqa: E402


def overview():
    page_overview.show()


def marine_console():
    page_marine.show()


def energy_console():
    page_energy.show()


def trust_validation():
    page_trust.show()


def stress_test():
    page_noise.show()


def pilot_proposal():
    page_pilot.show()


C.inject_global_css()
# Explicit URL paths: deep links (?hour=...) in the demo script and the video
# capture must not depend on function names. The paths keep the ones
# already shared, so old links still work.
nav = st.navigation(
    [
        st.Page(overview, title="Overview", url_path="overview", default=True),
        st.Page(marine_console, title="Marine console",
                url_path="marine_console"),
        st.Page(energy_console, title="Energy console",
                url_path="energy_console"),
        st.Page(trust_validation, title="Validation",
                url_path="trust_validation"),
        st.Page(stress_test, title="Noise stress test", url_path="stress_test"),
        st.Page(pilot_proposal, title="Pilot", url_path="pilot_proposal"),
    ],
    position="top",
)
C.glossary()
nav.run()
