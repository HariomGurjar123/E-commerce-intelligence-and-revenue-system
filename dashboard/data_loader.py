from pathlib import Path

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "reports"

DATA_DIR = BASE_DIR / "datasets" / "processed"


@st.cache_data(ttl=3600)
def load_report(filename: str):

    path = REPORT_DIR / filename

    return pd.read_csv(path)


@st.cache_data(ttl=3600)
def load_profiles():

    return load_report(
        "customer_segment_profiles.csv"
    )


@st.cache_data(ttl=3600)
def load_segments():

    df = pd.read_csv(
        DATA_DIR / "customer_segments.csv",
        usecols=["PC1", "PC2", "Segment"]
    )

    return df.sample(
        n=min(5000, len(df)),
        random_state=42
    )


@st.cache_data(ttl=3600)
def load_shap_importance():

    return load_report(
        "shap_feature_importance.csv"
    )




@st.cache_data(ttl=3600)
def load_customers():

    df = pd.read_csv(
        DATA_DIR / "serving_customers.csv"
    )

    return df.drop(
        columns=[
            "target_purchase",
            "target_spending"
        ],
        errors="ignore"
    )