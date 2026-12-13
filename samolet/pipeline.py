"""Raw-to-model transformation shared by training and serving.

The notebook fits encoders and scalers once and saves them in the model
bundle. The app loads the same objects and calls ``transform`` so a raw
apartment row goes through the exact steps the model was trained on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from samolet.artifacts import ModelBundle
from samolet.schema import (
    CATEGORICAL_COLUMNS,
    MEAN_ENCODING_COLUMNS,
    MODEL_RAW_FEATURES,
    NOMINAL_COLUMNS,
    NUMERIC_COLUMNS,
    OPTIONAL_RAW_FEATURES,
    ORDINAL_CATEGORIES,
    ORDINAL_COLUMNS,
)
from utils import feature_encoding, feature_scaling


@dataclass(frozen=True)
class SamoletPipeline:
    """Turns raw apartment rows into the matrix the saved model expects."""

    encoders: dict[str, Any]
    scalers: dict[str, Any]
    feature_names: list[str]
    metadata: dict[str, Any]

    @classmethod
    def from_bundle(cls, bundle: ModelBundle) -> "SamoletPipeline":
        return cls(
            encoders=bundle.encoders,
            scalers=bundle.scalers,
            feature_names=bundle.feature_names,
            metadata=bundle.metadata,
        )

    def prepare_input(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Validate, coerce, and fill raw rows before encoding.

        Only ``MODEL_RAW_FEATURES`` are required from the caller. The other
        columns the encoders need are filled with training defaults so the
        form and batch upload ask only for fields that affect the prediction.
        """
        missing = [col for col in MODEL_RAW_FEATURES if col not in raw.columns]
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")

        defaults = self.metadata["input_defaults"]
        data = raw.copy()

        for col in NUMERIC_COLUMNS:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors="coerce")

        for col in OPTIONAL_RAW_FEATURES:
            if col not in data.columns:
                data[col] = defaults[col]

        for col in NUMERIC_COLUMNS:
            if col in data.columns:
                data[col] = data[col].fillna(float(defaults[col]))

        for col in CATEGORICAL_COLUMNS + ["District"]:
            if col in data.columns:
                data[col] = (
                    data[col].astype("string").str.strip().fillna(str(defaults[col]))
                )

        for col in ORDINAL_COLUMNS:
            allowed = set(ORDINAL_CATEGORIES[col])
            data[col] = data[col].where(data[col].isin(allowed), str(defaults[col]))

        return data

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Run the full prepare -> encode -> select -> scale pipeline."""
        prepared = self.prepare_input(raw)

        encoded, _ = feature_encoding(
            prepared,
            ordinal_columns=ORDINAL_COLUMNS,
            nominal_columns=NOMINAL_COLUMNS,
            mean_encoding_columns=MEAN_ENCODING_COLUMNS,
            ordinal_categories=ORDINAL_CATEGORIES,
            encoders=self.encoders,
            handle_unknown="ignore",
        )
        selected = encoded.reindex(columns=self.feature_names, fill_value=0)

        scaled, _ = feature_scaling(
            selected,
            scaling_config=self.metadata["features"]["scaling_config"],
            scaler=self.scalers,
        )
        return scaled.astype(float)


def apply_outlier_bounds(data: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Keep rows inside the IQR limits learned from the training set."""
    if summary.empty:
        return data

    mask = pd.Series(True, index=data.index)
    for _, row in summary.iterrows():
        col = row["Column Name"]
        if col not in data.columns:
            continue
        series = data[col]
        inside = (series >= row["Lower Limit"]) & (series <= row["Upper Limit"])
        mask &= series.isna() | inside

    return data.loc[mask]


def build_input_defaults(train_reference: pd.DataFrame) -> dict[str, Any]:
    """Median numeric values and modal categorical values from training data."""
    defaults: dict[str, Any] = {}

    for col in NUMERIC_COLUMNS:
        defaults[col] = float(train_reference[col].median())

    for col in CATEGORICAL_COLUMNS + ["District"]:
        mode = train_reference[col].mode(dropna=True)
        defaults[col] = str(mode.iloc[0]) if not mode.empty else ""

    return defaults
