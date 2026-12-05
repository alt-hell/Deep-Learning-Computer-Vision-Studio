import os
import streamlit.components.v1 as components

_COMPONENT_DIR = os.path.dirname(os.path.abspath(__file__))
_motion_hero = components.declare_component("motion_hero", path=_COMPONENT_DIR)


def render_motion_hero(author: str = "Sohail Ansari", metrics_summary: dict | None = None):
    """Render an interactive React + Framer Motion hero stage with mouse-reactive neural lattice."""
    return _motion_hero(author=author, metrics=metrics_summary or {}, key="atelier_motion_hero", default=None)
