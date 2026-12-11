"""Compatibility entrypoint for the segregated Streamlit application."""

from pathlib import Path
from runpy import run_path


UI_MODULE = (
    Path(__file__).resolve().parent
    / "module_1_ui_safety"
    / "main.py"
)

run_path(str(UI_MODULE), run_name="__main__")
