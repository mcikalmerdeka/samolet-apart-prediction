"""About and model card view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from samolet.schema import (
    MODEL_RAW_FEATURES,
    TARGET_COLUMN,
    TARGET_UNIT,
    get_feature_definitions,
)
from samolet.ui import fmt_percent, fmt_rub


def _feature_table() -> pd.DataFrame:
    rows = []
    for name, meta in get_feature_definitions().items():
        if name == TARGET_COLUMN:
            status = "Target"
        elif name in MODEL_RAW_FEATURES:
            status = "Yes"
        else:
            status = "No"
        rows.append(
            {
                "Feature": name,
                "Description": meta["description"],
                "Type": f"{meta['data_type']} · {meta['specific_type']}",
                "Used by model": status,
            }
        )
    return pd.DataFrame(rows)


def render_about_tab(bundle, train_reference: pd.DataFrame) -> None:
    st.markdown(
        "A SAMOLET sales or pricing team needs a defensible starting price for a "
        "listing. This app estimates that price from layout and location, shows the "
        "range the forest considers plausible, and makes the model's drivers visible."
    )

    metrics = bundle.metadata["metrics"]["test"]
    metadata = bundle.metadata

    with st.container(border=True):
        st.markdown("**Model card**")
        st.markdown(
            f"- **Algorithm** · {metadata['model_type']}\n"
            f"- **Target** · {TARGET_COLUMN} in {TARGET_UNIT}\n"
            f"- **Training rows** · {metadata['split']['train']:,}\n"
            f"- **Validation rows** · {metadata['split']['validation']:,}\n"
            f"- **Test rows** · {metadata['split']['test']:,}\n"
            f"- **Features** · {len(bundle.feature_names)} after encoding and selection\n"
            f"- **Artifact** · models/rf_tuned_model.joblib\n"
            f"- **Test R2** · {metrics['r2']:.4f}\n"
            f"- **Test RMSE** · {fmt_rub(metrics['rmse'])}\n"
            f"- **Test MAE** · {fmt_rub(metrics['mae'])}\n"
            f"- **Test MAPE** · {fmt_percent(metrics['mape'])}\n"
            f"- **Best CV R2** · {metadata['best_cv_score']:.4f}"
        )

    st.markdown("**How a prediction is made**")
    st.markdown(
        "1. The form collects the eight fields the model uses.\n"
        "2. Missing optional fields are filled with training defaults.\n"
        "3. Categories are ordinal-, one-hot-, or target-encoded with the saved encoders.\n"
        "4. The selected features are scaled with the saved scalers.\n"
        "5. The fitted forest predicts the price; the 10th-90th percentiles of its "
        "trees form the likely range."
    )

    st.subheader("Data dictionary")
    st.dataframe(
        _feature_table(),
        hide_index=True,
        column_config={
            "Description": st.column_config.TextColumn("Description", width="large"),
            "Used by model": st.column_config.TextColumn("Used by model", width="small"),
        },
    )

    st.subheader("Limitations")
    st.markdown(
        "- The model is trained on SAMOLET listings concentrated in the Moscow region; "
        "it should not be used unchanged for other regions.\n"
        "- There are no time features, so market movements after the training snapshot "
        "are not reflected.\n"
        "- The IQR audit is diagnostic only; legitimate luxury listings stay in "
        "training, but the elite segment is sparse and the largest misses concentrate "
        "there.\n"
        "- Predictions reflect correlation, not causation, and are not formal appraisals.\n"
        "- The saved artifact is a scikit-learn pickle; retrain it when the dependency "
        "versions change materially."
    )

    with st.expander("Training data preview"):
        st.dataframe(train_reference.head(10), hide_index=True)

    st.subheader("Author")
    st.markdown(
        "Developed by **Muhammad Cikal Merdeka** · Data Analyst / Data Scientist\n\n"
        "[Email](mailto:mcikalmerdeka@gmail.com) · "
        "[GitHub](https://github.com/mcikalmerdeka) · "
        "[LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)"
    )
