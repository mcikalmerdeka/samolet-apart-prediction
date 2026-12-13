"""Model and market insights view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from samolet.analytics import (
    district_benchmarks,
    error_by_price_band,
    evaluate_test_frame,
)
from samolet.schema import TARGET_COLUMN, display_feature
from samolet.ui import (
    class_mix_chart,
    district_benchmark_chart,
    distribution_chart,
    error_band_chart,
    fmt_percent,
    fmt_rub,
    importance_chart,
    price_vs_actual_chart,
    residual_chart,
)


@st.cache_data(show_spinner=False)
def _metrics(_model, frame: pd.DataFrame) -> dict[str, float]:
    return evaluate_test_frame(_model, frame)


@st.cache_data(show_spinner=False)
def _predictions(_model, frame: pd.DataFrame):
    return _model.predict(frame[list(_model.feature_names_in_)])


def _importance_table(bundle, method: str) -> tuple[pd.DataFrame, str]:
    key = "gini" if method == "Gini" else "permutation"
    table = pd.DataFrame(bundle.metadata["importance"][key])
    value_col = "importance" if "importance" in table.columns else "importance_mean"
    table["label"] = table["feature"].map(display_feature)
    return table.nlargest(15, value_col), value_col


def render_insights_tab(
    bundle,
    test_preprocessed: pd.DataFrame,
    train_reference: pd.DataFrame,
    district_summary,
) -> None:
    st.markdown(
        "How the model performs on held-out listings, what drives its decisions, "
        "and how prices vary across the Moscow region."
    )

    metrics = _metrics(bundle.model, test_preprocessed)
    with st.container(horizontal=True):
        st.metric("Test R2", f"{metrics['r2']:.3f}", border=True)
        st.metric("RMSE", fmt_rub(metrics["rmse"]), border=True)
        st.metric("MAE", fmt_rub(metrics["mae"]), border=True)
        st.metric("MAPE", fmt_percent(metrics["mape"]), border=True)

    st.caption(
        f"Evaluated on the notebook's untouched 5% test split "
        f"({len(test_preprocessed):,} listings, random_state=42)."
    )

    predictions = _predictions(bundle.model, test_preprocessed)
    actual = test_preprocessed[TARGET_COLUMN].to_numpy()
    frame = pd.DataFrame(
        {
            "actual": actual,
            "predicted": predictions,
            "residual": actual - predictions,
        }
    )

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Predicted vs actual**")
            st.altair_chart(price_vs_actual_chart(frame), width="stretch")
            st.caption("The dashed line is a perfect prediction.")
    with right:
        with st.container(border=True):
            st.markdown("**Residuals**")
            st.altair_chart(residual_chart(frame), width="stretch")
            st.caption("Positive residuals mean the model under-predicted the price.")

    st.subheader("What drives the model")
    method = st.segmented_control(
        "Importance method",
        ["Gini", "Permutation"],
        default="Permutation",
        key="importance_method",
    )
    table, value_col = _importance_table(bundle, method or "Permutation")
    with st.container(border=True):
        st.altair_chart(
            importance_chart(table, value_col=value_col, label_col="label"),
            width="stretch",
        )
    st.caption(
        "Gini importance comes from the forest's impurity reduction. Permutation "
        "importance measures the R2 drop when a feature is shuffled on validation data."
    )

    st.subheader("District benchmarks")
    benchmarks = district_benchmarks(district_summary, top_n=15)
    with st.container(border=True):
        st.altair_chart(district_benchmark_chart(benchmarks), width="stretch")
    with st.expander("All district benchmarks"):
        st.dataframe(district_summary, hide_index=True)

    st.subheader("Market overview")
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Price distribution**")
            st.altair_chart(
                distribution_chart(train_reference, TARGET_COLUMN), width="stretch"
            )
    with right:
        with st.container(border=True):
            st.markdown("**Class mix**")
            st.altair_chart(class_mix_chart(train_reference), width="stretch")

    bands = error_by_price_band(test_preprocessed, predictions)
    with st.container(border=True):
        st.markdown("**Error by price band**")
        st.altair_chart(error_band_chart(bands), width="stretch")
        st.dataframe(bands, hide_index=True)
