"""Model and market analytics with no Streamlit dependency."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

from samolet.pipeline import SamoletPipeline
from samolet.schema import (
    DISTRICT_SUMMARY_COLUMNS,
    MODEL_RAW_FEATURES,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    display_feature,
)


def flatten_metrics(eval_result: dict) -> dict[str, float]:
    """Turn ``eval_regression``'s nested output into a flat metrics dict."""
    flat: dict[str, float] = {}
    for metric in ("r2", "rmse", "mae", "mape", "mse"):
        node = eval_result.get(metric)
        if isinstance(node, dict) and "test" in node:
            flat[metric] = float(node["test"])

    cv = eval_result.get("cv", {})
    for metric in ("r2", "rmse", "mae", "mape"):
        node = cv.get(metric)
        if node:
            flat[f"cv_{metric}_mean"] = float(node["test_mean"])
            flat[f"cv_{metric}_std"] = float(node["test_std"])

    return flat


def price_intervals(
    model: Any,
    model_input: pd.DataFrame,
    lower: int = 10,
    upper: int = 90,
) -> tuple[np.ndarray, np.ndarray]:
    """Percentiles of the per-tree predictions for every row in one pass."""
    features = np.asarray(model_input, dtype=float)
    tree_predictions = np.array([tree.predict(features) for tree in model.estimators_])
    return (
        np.percentile(tree_predictions, lower, axis=0),
        np.percentile(tree_predictions, upper, axis=0),
    )


def price_interval(
    model: Any,
    model_input: pd.DataFrame,
    lower: int = 10,
    upper: int = 90,
) -> tuple[float, float]:
    """Percentiles of the per-tree predictions for one apartment row."""
    lows, highs = price_intervals(model, model_input, lower=lower, upper=upper)
    return float(lows[0]), float(highs[0])


def price_per_sqm(price: float, area: float) -> float:
    if area <= 0:
        raise ValueError("area must be greater than 0")
    return float(price) / float(area)


def district_context(
    district: str, district_summary: pd.DataFrame
) -> dict[str, Any] | None:
    matches = district_summary.loc[district_summary["District"] == district]
    if matches.empty:
        return None
    row = matches.iloc[0]
    return {
        column: row[column]
        for column in DISTRICT_SUMMARY_COLUMNS
        if column != "District"
    }


def sensitivity_table(
    model: Any,
    pipeline: SamoletPipeline,
    raw_row: pd.DataFrame,
    defaults: dict[str, Any],
    top_n: int = 6,
) -> pd.DataFrame:
    """Prediction change when one field is set to its typical training value.

    This is a one-at-a-time counterfactual, not an additive attribution: it
    answers "how much does this field matter for this apartment?" without
    pretending the effects sum to the prediction.
    """
    baseline = float(model.predict(pipeline.transform(raw_row))[0])
    rows = []

    for feature in MODEL_RAW_FEATURES:
        if feature not in raw_row.columns:
            continue
        counterfactual = raw_row.copy()
        counterfactual[feature] = defaults[feature]
        counterfactual_price = float(model.predict(pipeline.transform(counterfactual))[0])
        rows.append(
            {
                "feature": feature,
                "label": display_feature(feature),
                "input": raw_row.iloc[0][feature],
                "default": defaults[feature],
                "delta": baseline - counterfactual_price,
            }
        )

    table = pd.DataFrame(rows)
    order = table["delta"].abs().sort_values(ascending=False).index
    return table.loc[order].head(top_n).reset_index(drop=True)


def score_batch(
    model: Any, pipeline: SamoletPipeline, raw: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Score every row, add price/interval columns, and summarise the batch."""
    data = raw.reset_index(drop=True).copy()
    model_input = pipeline.transform(data)
    predictions = np.asarray(model.predict(model_input), dtype=float)

    area = pd.to_numeric(data["TotalArea"], errors="coerce").to_numpy(dtype=float)
    safe_area = np.where(area > 0, area, 1.0)
    data["predicted_price"] = predictions
    data["price_per_sqm"] = np.where(area > 0, predictions / safe_area, np.nan)
    lows, highs = price_intervals(model, model_input)
    data["interval_low"] = lows
    data["interval_high"] = highs

    summary = {
        "rows": int(len(data)),
        "median_price": float(np.median(predictions)),
        "total_value": float(predictions.sum()),
    }

    if TARGET_COLUMN in data.columns:
        actual = pd.to_numeric(data[TARGET_COLUMN], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(actual) & (actual != 0)
        if valid.any():
            safe_actual = np.where(valid, actual, 1.0)
            data["error_pct"] = np.where(
                valid, (predictions - actual) / safe_actual * 100, np.nan
            )
            summary["mape"] = float(
                np.mean(np.abs((predictions[valid] - actual[valid]) / actual[valid]))
            )

    return data, summary


def evaluate_test_frame(model: Any, test_preprocessed: pd.DataFrame) -> dict[str, float]:
    feature_names = list(model.feature_names_in_)
    predictions = model.predict(test_preprocessed[feature_names])
    actual = test_preprocessed[TARGET_COLUMN].to_numpy(dtype=float)
    return {
        "r2": float(r2_score(actual, predictions)),
        "rmse": float(root_mean_squared_error(actual, predictions)),
        "mae": float(mean_absolute_error(actual, predictions)),
        "mape": float(mean_absolute_percentage_error(actual, predictions)),
    }


def error_by_price_band(
    test_preprocessed: pd.DataFrame,
    predictions: np.ndarray,
    n_bands: int = 4,
) -> pd.DataFrame:
    actual = test_preprocessed[TARGET_COLUMN].to_numpy(dtype=float)
    predicted = np.asarray(predictions, dtype=float)
    bands = pd.qcut(actual, q=n_bands, duplicates="drop")

    frame = pd.DataFrame(
        {"price_band": bands.astype(str), "actual": actual, "predicted": predicted}
    )
    frame["abs_error"] = (frame["predicted"] - frame["actual"]).abs()
    frame["ape"] = frame["abs_error"] / frame["actual"].replace(0, np.nan)

    table = (
        frame.groupby("price_band", observed=True)
        .agg(
            listings=("actual", "size"),
            mae=("abs_error", "mean"),
            mape=("ape", "mean"),
            median_actual=("actual", "median"),
        )
        .reset_index()
        .sort_values("median_actual")
        .reset_index(drop=True)
    )
    return table


def district_benchmarks(
    district_summary: pd.DataFrame,
    top_n: int = 15,
    metric: str = "median_price_per_sqm",
) -> pd.DataFrame:
    return (
        district_summary.dropna(subset=[metric])
        .sort_values(metric, ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def invalid_apartment_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Rows whose values make a price estimate meaningless."""
    area = (
        pd.to_numeric(raw["TotalArea"], errors="coerce")
        if "TotalArea" in raw.columns
        else pd.Series(np.nan, index=raw.index)
    )
    ceiling = (
        pd.to_numeric(raw["CeilingHeight"], errors="coerce")
        if "CeilingHeight" in raw.columns
        else pd.Series(np.nan, index=raw.index)
    )
    floors_total = (
        pd.to_numeric(raw["FloorsTotal"], errors="coerce")
        if "FloorsTotal" in raw.columns
        else pd.Series(np.nan, index=raw.index)
    )
    floor = (
        pd.to_numeric(raw["Floor"], errors="coerce")
        if "Floor" in raw.columns
        else pd.Series([None] * len(raw), index=raw.index)
    )

    rows = []
    for position in range(len(raw)):
        reasons = []
        area_value = area.iloc[position]
        ceiling_value = ceiling.iloc[position]
        floors_value = floors_total.iloc[position]
        floor_value = floor.iloc[position]

        if pd.isna(area_value) or area_value <= 0:
            reasons.append("Total area must be a number greater than 0.")
        if pd.isna(ceiling_value) or ceiling_value <= 0:
            reasons.append("Ceiling height must be a number greater than 0.")
        if pd.isna(floors_value) or floors_value < 1:
            reasons.append("Total floors must be a number of at least 1.")
        if pd.notna(floor_value):
            if floor_value < 0:
                reasons.append("Floor cannot be negative.")
            if pd.notna(floors_value) and floor_value > floors_value:
                reasons.append(
                    "Floor cannot be higher than the total number of floors."
                )
        if reasons:
            rows.append({"row": position + 1, "reasons": " ".join(reasons)})

    return pd.DataFrame(rows, columns=["row", "reasons"])


def numeric_coercion_report(raw: pd.DataFrame) -> dict[str, int]:
    """Count non-numeric values that will be filled with training medians."""
    report: dict[str, int] = {}
    for column in NUMERIC_COLUMNS:
        if column not in raw.columns:
            continue
        original = raw[column]
        coerced = pd.to_numeric(original, errors="coerce")
        count = int((original.notna() & coerced.isna()).sum())
        if count:
            report[column] = count
    return report


def unknown_value_report(
    raw: pd.DataFrame, categorical_values: dict[str, list[Any]]
) -> dict[str, list[str]]:
    report: dict[str, list[str]] = {}
    for column, allowed in categorical_values.items():
        if column not in raw.columns:
            continue
        known = {str(value).strip() for value in allowed}
        values = raw[column].dropna().astype(str).str.strip()
        unknown = sorted(set(values) - known)
        if unknown:
            report[column] = unknown
    return report


def validate_apartment(
    area: float, ceiling: float, floor: int | None, floors_total: int
) -> list[str]:
    errors: list[str] = []
    if area <= 0:
        errors.append("Total area must be greater than 0.")
    if ceiling <= 0:
        errors.append("Ceiling height must be greater than 0.")
    if floors_total < 1:
        errors.append("Total floors must be at least 1.")
    if floor is not None:
        if floor < 0:
            errors.append("Floor cannot be negative.")
        if floor > floors_total:
            errors.append("Floor cannot be higher than the total number of floors.")
    return errors
