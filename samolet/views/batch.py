"""Batch scoring view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from samolet.analytics import (
    invalid_apartment_rows,
    numeric_coercion_report,
    score_batch,
    unknown_value_report,
)
from samolet.config import BATCH_EXAMPLE_PATH
from samolet.schema import MODEL_RAW_FEATURES
from samolet.ui import fmt_percent, fmt_rub, fmt_rub_compact


def _drop_unnamed(frame: pd.DataFrame) -> pd.DataFrame:
    keep = [col for col in frame.columns if not str(col).startswith("Unnamed:")]
    return frame.loc[:, keep].reset_index(drop=True)


def _read_upload(uploaded) -> pd.DataFrame | None:
    try:
        return _drop_unnamed(pd.read_csv(uploaded))
    except Exception as exc:
        st.error(f"Could not read the CSV: {exc}")
        return None


def _display_table(scored: pd.DataFrame) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "Row": range(1, len(scored) + 1),
            "District": scored["District"].astype(str),
            "Class": scored["Class"].astype(str),
            "Area (m2)": pd.to_numeric(scored["TotalArea"], errors="coerce"),
            "Predicted price": scored["predicted_price"].astype(float),
            "Price per m2": scored["price_per_sqm"].astype(float),
            "80% low": scored["interval_low"].astype(float),
            "80% high": scored["interval_high"].astype(float),
        }
    )
    if "error_pct" in scored.columns:
        table["Error %"] = scored["error_pct"].astype(float)
    return table


def _render_results(raw: pd.DataFrame, scored: pd.DataFrame, summary: dict) -> None:
    with st.container(horizontal=True):
        st.metric("Rows scored", f"{summary['rows']:,}", border=True)
        st.metric(
            "Median predicted price", fmt_rub(summary["median_price"]), border=True
        )
        st.metric(
            "Portfolio value", fmt_rub_compact(summary["total_value"]), border=True
        )
        if "mape" in summary:
            st.metric("MAPE", fmt_percent(summary["mape"]), border=True)

    if "mape" in summary:
        st.caption(
            "MAPE uses the uploaded TotalCost column. Rows with a missing or zero "
            "actual price are excluded from that metric."
        )
    else:
        st.caption(
            "No TotalCost column in the upload, so accuracy versus actual prices "
            "cannot be computed."
        )

    st.dataframe(
        _display_table(scored),
        hide_index=True,
        column_config={
            "Area (m2)": st.column_config.NumberColumn("Area (m2)", format="%.1f"),
            "Predicted price": st.column_config.NumberColumn(
                "Predicted price (RUB)", format="%.0f"
            ),
            "Price per m2": st.column_config.NumberColumn(
                "Price per m2 (RUB)", format="%.0f"
            ),
            "80% low": st.column_config.NumberColumn("80% low (RUB)", format="%.0f"),
            "80% high": st.column_config.NumberColumn("80% high (RUB)", format="%.0f"),
            "Error %": st.column_config.NumberColumn("Error %", format="%+.1f"),
        },
    )

    st.download_button(
        "Download predictions as CSV",
        data=scored.to_csv(index=False).encode("utf-8"),
        file_name="samolet_price_predictions.csv",
        mime="text/csv",
        icon=":material/download:",
    )

    with st.expander("Input preview"):
        st.dataframe(raw.head(20), hide_index=True)


def render_batch_tab(bundle, pipeline, district_summary) -> None:
    st.markdown(
        "Upload a listing CSV and score every row in one pass. The file needs the "
        "eight fields the model uses; TotalCost is optional and enables an accuracy check."
    )

    source = st.segmented_control(
        "Data source",
        ["Upload CSV", "Example data"],
        default="Upload CSV",
        key="batch_source",
    )

    raw = None
    if source == "Upload CSV":
        uploaded = st.file_uploader(
            "Apartment CSV",
            type="csv",
            help="Same columns as the training data. Unnamed index columns are ignored.",
        )
        if uploaded is not None:
            raw = _read_upload(uploaded)
    elif source == "Example data":
        raw = _drop_unnamed(pd.read_csv(BATCH_EXAMPLE_PATH))
        st.caption("Using the 20-row example from data/batch_example.csv.")

    if raw is None:
        with st.expander("Expected columns"):
            st.markdown(
                "- " + "\n- ".join(MODEL_RAW_FEATURES) + "\n\n"
                "The remaining training columns are optional; the app fills them with "
                "training defaults. TotalCost is optional and is only used for MAPE."
            )
        return

    if raw.empty:
        st.error("The uploaded file has no rows.")
        return

    missing = [col for col in MODEL_RAW_FEATURES if col not in raw.columns]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        return

    unknowns = unknown_value_report(raw, bundle.categorical_values)
    if unknowns:
        parts = [f"{col}: {', '.join(values[:5])}" for col, values in unknowns.items()]
        st.warning(
            "Unrecognized values will use the encoder's fallback. " + " | ".join(parts)
        )

    coercions = numeric_coercion_report(raw)
    if coercions:
        parts = [f"{col}: {count}" for col, count in coercions.items()]
        st.warning(
            "Non-numeric numeric values will be filled with training medians. "
            + " | ".join(parts)
        )

    invalid = invalid_apartment_rows(raw)
    if not invalid.empty:
        row_list = ", ".join(str(int(row)) for row in invalid["row"].head(10))
        st.warning(
            f"{len(invalid)} row(s) will not be scored because of impossible values: "
            f"{row_list}. " + " ".join(invalid["reasons"].head(3))
        )
        raw = raw.drop(index=invalid["row"] - 1).reset_index(drop=True)
        if raw.empty:
            st.error("No rows remain after validation.")
            return

    try:
        scored, summary = score_batch(bundle.model, pipeline, raw)
        _render_results(raw, scored, summary)
    except Exception as exc:  # surface the real reason instead of a blank page
        st.error(f"Could not score the batch: {exc}")
