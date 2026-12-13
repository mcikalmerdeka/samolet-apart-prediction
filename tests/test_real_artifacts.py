import numpy as np
import pandas as pd
import pytest

from samolet.analytics import evaluate_test_frame
from samolet.config import (
    BATCH_EXAMPLE_PATH,
    DISTRICT_SUMMARY_PATH,
    TEST_PREPROCESSED_PATH,
    TEST_RAW_PATH,
)
from samolet.pipeline import SamoletPipeline
from samolet.schema import DISTRICT_SUMMARY_COLUMNS, MODEL_RAW_FEATURES


def test_metadata_contract(real_bundle):
    meta = real_bundle.metadata
    assert meta["schema_version"] == 1
    assert len(real_bundle.feature_names) == len(meta["features"]["selected"])
    assert real_bundle.feature_names == meta["features"]["selected"]
    assert meta["metrics"]["test"]["r2"] > 0
    assert meta["district_count"] == len(real_bundle.categorical_values["District"])
    assert meta["features"]["raw_used"] == MODEL_RAW_FEATURES
    assert "Floor" not in meta["features"]["raw_used"]


def test_district_summary_contract(real_bundle):
    summary = pd.read_csv(DISTRICT_SUMMARY_PATH)
    assert list(summary.columns) == DISTRICT_SUMMARY_COLUMNS
    assert len(summary) == real_bundle.metadata["district_count"]


def test_raw_and_preprocessed_rows_predict_identically(real_bundle):
    raw = pd.read_csv(TEST_RAW_PATH)
    pre = pd.read_csv(TEST_PREPROCESSED_PATH)
    pipeline = SamoletPipeline.from_bundle(real_bundle)
    raw_pred = real_bundle.model.predict(pipeline.transform(raw[MODEL_RAW_FEATURES]))
    pre_pred = real_bundle.model.predict(pre[real_bundle.feature_names])
    assert np.allclose(raw_pred, pre_pred)


def test_evaluate_test_frame_matches_metadata(real_bundle):
    pre = pd.read_csv(TEST_PREPROCESSED_PATH)
    metrics = evaluate_test_frame(real_bundle.model, pre)
    assert metrics["r2"] == pytest.approx(
        real_bundle.metadata["metrics"]["test"]["r2"], abs=1e-6
    )


def test_batch_example_scores(real_bundle):
    raw = pd.read_csv(BATCH_EXAMPLE_PATH)
    pipeline = SamoletPipeline.from_bundle(real_bundle)
    predictions = real_bundle.model.predict(pipeline.transform(raw[MODEL_RAW_FEATURES]))
    assert len(predictions) == len(raw)
    assert np.isfinite(predictions).all()
