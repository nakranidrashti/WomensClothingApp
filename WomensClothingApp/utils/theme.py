
from pathlib import Path
import streamlit as st

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
CSS_FILE = ASSETS_DIR / "style.css"

# Application configuration
APP_NAME = "Clothing Intelligence"

THEME = {
    "primary": "#635BDB",
    "primary_dark": "#5148C7",
    "sidebar": "#111827",
    "sidebar_text": "#D1D5DB",
    "background": "#F7F8FC",
    "surface": "#FFFFFF",
    "text": "#172033",
    "muted": "#718096",
    "border": "#E8EAF1",
    "success": "#159D72",
    "danger": "#DC5B68",
}


def load_css():
    """Load the centralized application stylesheet."""

    if not CSS_FILE.exists():
        st.warning("Stylesheet not found. Using default styling.")
        return

    with open(CSS_FILE, "r", encoding="utf-8") as file:
        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )
