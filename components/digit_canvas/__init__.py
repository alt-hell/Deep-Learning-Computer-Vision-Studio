import os
import streamlit.components.v1 as components

_COMPONENT_DIR = os.path.dirname(os.path.abspath(__file__))
_digit_canvas = components.declare_component("digit_canvas", path=_COMPONENT_DIR)


def digit_canvas(key: str = "mnist_canvas", stroke_width: int = 18):
    """Render an interactive neon-dark HTML5 digit drawing canvas and return PNG data URL."""
    return _digit_canvas(stroke_width=stroke_width, key=key, default=None)
