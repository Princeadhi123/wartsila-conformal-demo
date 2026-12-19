import sys
from pathlib import Path

from streamlit.testing.v1 import element_tree as _et

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


# AppTest (Streamlit 1.52) models button groups as multi-select only, so a
# single-select st.segmented_control, whose session-state value is a scalar,
# crashes when AppTest serialises widget state on the next run. The real
# frontend sends a single selection as a one-element index list; do the same.
_button_group_value = _et.ButtonGroup.value.fget


def _scalar_safe_value(self):
    v = _button_group_value(self)
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


# Newer test harnesses handle single-select button groups themselves; patching
# them would turn the scalar selection into a list.
import streamlit as _st  # noqa: E402

if tuple(int(x) for x in _st.__version__.split(".")[:2]) < (1, 68):
    _et.ButtonGroup.value = property(_scalar_safe_value)
