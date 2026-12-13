"""SAMOLET apartment price intelligence — Streamlit entry point."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from samolet.artifacts import ArtifactError, load_bundle
from samolet.config import (
    DISTRICT_SUMMARY_PATH,
    TEST_PREPROCESSED_PATH,
    TRAIN_REFERENCE_PATH,
)
from samolet.pipeline import SamoletPipeline
from samolet.views import (
    render_about_tab,
    render_batch_tab,
    render_insights_tab,
    render_predict_tab,
)

st.set_page_config(
    page_title="SAMOLET Price Intelligence",
    page_icon=":material/apartment:",
    layout="wide",
)


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data
def get_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


try:
    bundle = get_bundle()
except ArtifactError as exc:
    st.error(str(exc))
    st.stop()

pipeline = SamoletPipeline.from_bundle(bundle)

try:
    train_reference = get_csv(str(TRAIN_REFERENCE_PATH))
    district_summary = get_csv(str(DISTRICT_SUMMARY_PATH))
    test_preprocessed = get_csv(str(TEST_PREPROCESSED_PATH))
except FileNotFoundError as exc:
    st.error(
        f"Missing data file: {exc.filename}. Run the training notebook to regenerate "
        "the artifacts and CSV deliverables."
    )
    st.stop()

st.title("SAMOLET apartment price intelligence")
st.caption(
    "Price a listing from its layout and location, score a batch, and see how "
    "the model reaches its estimate."
)

with st.container(horizontal=True):
    st.badge(
        bundle.metadata.get("model_type", "Random forest"),
        icon=":material/model_training:",
        color="blue",
    )
    st.badge(
        f"R² {bundle.metadata['metrics']['test']['r2']:.3f} on test",
        icon=":material/target:",
        color="green",
    )
    st.badge(
        f"{len(bundle.feature_names)} model features",
        icon=":material/tune:",
        color="gray",
    )
    st.badge(
        f"{bundle.metadata['district_count']} districts",
        icon=":material/location_on:",
        color="gray",
    )

tab_predict, tab_batch, tab_insights, tab_about = st.tabs(
    ["Predict", "Batch", "Insights", "About"]
)

with tab_predict:
    render_predict_tab(bundle, pipeline, train_reference, district_summary)

with tab_batch:
    render_batch_tab(bundle, pipeline, district_summary)

with tab_insights:
    render_insights_tab(bundle, test_preprocessed, train_reference, district_summary)

with tab_about:
    render_about_tab(bundle, train_reference)

st.caption(
    "Trained on SAMOLET listings concentrated in the Moscow region. "
    "Estimates are model outputs, not formal appraisals."
)
