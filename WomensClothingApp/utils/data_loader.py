
from pathlib import Path
import pandas as pd
import streamlit as st

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset location
DATA_PATH = BASE_DIR / "saved_data" / "womens_clothing_final.pkl"


@st.cache_data(show_spinner="Loading clothing reviews dataset...")
def load_data():
    """
    Load the preprocessed Women's Clothing Reviews dataset.
    Cached to avoid repeated file loading.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_pickle(DATA_PATH)

    if df.empty:
        raise ValueError("The dataset is empty.")

    return df


def get_dataset_summary(df):
    """Return basic dataset information."""

    return {
        "total_reviews": len(df),
        "total_columns": len(df.columns),
        "average_rating": (
            df["rating"].mean()
            if "rating" in df.columns else None
        ),
        "recommendation_rate": (
            df["recommend_flag"].mean() * 100
            if "recommend_flag" in df.columns else None
        ),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum())
    }
