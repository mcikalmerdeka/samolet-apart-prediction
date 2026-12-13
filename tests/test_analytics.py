import numpy as np
import pandas as pd
import pytest

from samolet.analytics import (
    district_benchmarks,
    district_context,
    error_by_price_band,
    evaluate_test_frame,
    flatten_metrics,
    invalid_apartment_rows,
    price_interval,
    price_intervals,
    price_per_sqm,
    score_batch,
    sensitivity_table,
    numeric_coercion_report,
    unknown_value_report,
    validate_apartment,
)
from samolet.schema import TARGET_COLUMN


def test_flatten_metrics_reads_single_run_and_cv():
    raw = {
        "r2": {"test": 0.9, "train": 0.95},
        "rmse": {"test": 100.0, "train": 50.0},
        "mae": {"test": 70.0, "train": 40.0},
        "mape": {"test": 0.05, "train": 0.03},
        "mse": {"test": 10_000.0, "train": 2_500.0},
        "cv": {
            "r2": {
                "test_mean": 0.88,
                "test_std": 0.01,
                "train_mean": 0.9,
                "train_std": 0.01,
            }
        },
    }
    flat = flatten_metrics(raw)
    assert flat["r2"] == 0.9
    assert flat["cv_r2_mean"] == 0.88
    assert flat["mape"] == 0.05


def test_price_interval_orders_percentiles(bundle, pipeline, raw_frame):
    model_input = pipeline.transform(raw_frame.head(1))
    low, high = price_interval(bundle.model, model_input)
    assert low <= high
    assert np.isfinite([low, high]).all()


def test_price_per_sqm_rejects_zero_area():
    with pytest.raises(ValueError, match="area"):
        price_per_sqm(1_000_000, 0)


def test_validate_apartment_rejects_impossible_values():
    assert validate_apartment(0, 2.7, 1, 10)
    assert validate_apartment(50, 0, 1, 10)
    assert validate_apartment(50, 2.7, 11, 10)
    assert validate_apartment(50, 2.7, 1, 10) == []
    assert validate_apartment(50, 2.7, None, 10) == []


def test_district_context_and_benchmarks():
    summary = pd.DataFrame(
        {
            "District": ["A", "B"],
            "listings": [10, 5],
            "median_price": [5_000_000, 8_000_000],
            "median_price_per_sqm": [100_000, 200_000],
            "median_area": [50.0, 40.0],
            "dominant_class": ["Комфорт", "Бизнес"],
        }
    )
    assert district_context("A", summary)["listings"] == 10
    assert district_context("Z", summary) is None
    assert list(district_benchmarks(summary, top_n=1)["District"]) == ["B"]


def test_sensitivity_table_is_finite(bundle, pipeline, raw_frame):
    raw = raw_frame.head(1)
    table = sensitivity_table(
        bundle.model, pipeline, raw, bundle.metadata["input_defaults"]
    )
    assert {"feature", "label", "delta"} <= set(table.columns)
    assert np.isfinite(table["delta"]).all()


def test_score_batch_adds_predictions_and_summary(bundle, pipeline, raw_frame):
    raw = raw_frame.head(6)
    scored, summary = score_batch(bundle.model, pipeline, raw)
    assert len(scored) == 6
    assert {"predicted_price", "price_per_sqm"} <= set(scored.columns)
    assert summary["rows"] == 6


def test_unknown_value_report_lists_only_unknowns(bundle):
    raw = pd.DataFrame(
        {"District": ["A", "Z"], "Class": ["Комфорт", "???"], "TotalArea": [50, 60]}
    )
    report = unknown_value_report(raw, bundle.categorical_values)
    assert report["District"] == ["Z"]
    assert report["Class"] == ["???"]


def test_error_by_price_band_covers_all_rows():
    test_frame = pd.DataFrame(
        {
            "TotalArea": [50.0] * 8,
            "District": [100.0] * 8,
            TARGET_COLUMN: [1_000_000 * i for i in range(1, 9)],
        }
    )
    predictions = np.array([1_100_000 * i for i in range(1, 9)])
    bands = error_by_price_band(test_frame, predictions, n_bands=2)
    assert bands["listings"].sum() == 8


def test_evaluate_test_frame_returns_finite(bundle):
    frame = pd.DataFrame({name: [0.0] for name in bundle.feature_names})
    frame = pd.concat([frame] * 4, ignore_index=True)
    frame[TARGET_COLUMN] = [1_000_000.0, 2_000_000.0, 3_000_000.0, 4_000_000.0]
    metrics = evaluate_test_frame(bundle.model, frame)
    assert np.isfinite(list(metrics.values())).all()


def test_price_intervals_match_single_row(bundle, pipeline, raw_frame):
    model_input = pipeline.transform(raw_frame.head(3))
    lows, highs = price_intervals(bundle.model, model_input)
    singles = [
        price_interval(bundle.model, model_input.iloc[[i]]) for i in range(3)
    ]
    assert np.allclose(lows, [value[0] for value in singles])
    assert np.allclose(highs, [value[1] for value in singles])


def test_numeric_coercion_report_counts_bad_values():
    raw = pd.DataFrame(
        {
            "TotalArea": ["50", "bad", None],
            "CeilingHeight": [2.7, 2.8, 2.9],
        }
    )
    assert numeric_coercion_report(raw) == {"TotalArea": 1}


def test_invalid_apartment_rows_flags_impossible_values():
    raw = pd.DataFrame(
        {
            "TotalArea": [50.0, -1.0, 0.0],
            "CeilingHeight": [2.7, 2.7, 0.0],
            "FloorsTotal": [10, 10, 10],
            "Floor": [5, 5, 11],
        }
    )
    invalid = invalid_apartment_rows(raw)
    assert list(invalid["row"]) == [2, 3]
    assert "Total area" in invalid.iloc[0]["reasons"]
    assert "Floor cannot be higher" in invalid.iloc[1]["reasons"]


def test_score_batch_does_not_warn_on_zero_area(bundle, pipeline, raw_frame):
    import warnings

    raw = raw_frame.head(1).copy()
    raw["TotalArea"] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scored, _ = score_batch(bundle.model, pipeline, raw)
    assert np.isnan(scored.loc[0, "price_per_sqm"])
