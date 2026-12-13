import numpy as np
import pandas as pd
import pytest

from samolet.pipeline import SamoletPipeline, apply_outlier_bounds, build_input_defaults
from samolet.schema import MODEL_RAW_FEATURES, OPTIONAL_RAW_FEATURES


def test_transform_returns_feature_order_and_finite(bundle, pipeline, raw_frame):
    result = pipeline.transform(raw_frame[MODEL_RAW_FEATURES].head(5))
    assert list(result.columns) == bundle.feature_names
    assert result.notna().all().all()
    assert np.isfinite(result.to_numpy(dtype=float)).all()


def test_prepare_input_fills_optional_columns(pipeline, raw_frame):
    prepared = pipeline.prepare_input(raw_frame[MODEL_RAW_FEATURES].head(3))
    assert set(OPTIONAL_RAW_FEATURES) <= set(prepared.columns)
    assert prepared.notna().all().all()


def test_missing_required_column_names_it(pipeline, raw_frame):
    raw = raw_frame[MODEL_RAW_FEATURES].head(2).drop(columns=["District"])
    with pytest.raises(ValueError, match="District"):
        pipeline.transform(raw)


def test_prepare_input_coerces_non_numeric(pipeline, raw_frame):
    raw = raw_frame[MODEL_RAW_FEATURES].head(2).copy()
    raw["TotalArea"] = raw["TotalArea"].astype(object)
    raw.loc[raw.index[0], "TotalArea"] = "not a number"
    prepared = pipeline.prepare_input(raw)
    value = prepared.loc[raw.index[0], "TotalArea"]
    assert isinstance(value, (int, float, np.floating))
    assert np.isfinite(value)


def test_unknown_ordinal_uses_default(pipeline, raw_frame, bundle):
    raw = raw_frame[MODEL_RAW_FEATURES].head(1).copy()
    raw["Class"] = "Unknown class"
    prepared = pipeline.prepare_input(raw)
    assert (
        prepared.loc[prepared.index[0], "Class"]
        == bundle.metadata["input_defaults"]["Class"]
    )
    assert np.isfinite(pipeline.transform(raw).to_numpy(dtype=float)).all()


def test_unknown_district_still_finite(pipeline, raw_frame):
    raw = raw_frame[MODEL_RAW_FEATURES].head(1).copy()
    raw["District"] = "Never seen district"
    assert np.isfinite(pipeline.transform(raw).to_numpy(dtype=float)).all()


def test_apply_outlier_bounds():
    data = pd.DataFrame({"TotalArea": [10.0, 50.0, 200.0], "Other": [1, 2, 3]})
    summary = pd.DataFrame(
        {"Column Name": ["TotalArea"], "Lower Limit": [20.0], "Upper Limit": [100.0]}
    )
    assert list(apply_outlier_bounds(data, summary)["Other"]) == [2]


def test_build_input_defaults_uses_median_and_mode(raw_frame):
    defaults = build_input_defaults(raw_frame)
    assert defaults["TotalArea"] == pytest.approx(raw_frame["TotalArea"].median())
    assert defaults["District"] in set(raw_frame["District"])
    assert set(defaults) == set(MODEL_RAW_FEATURES) | set(OPTIONAL_RAW_FEATURES)
