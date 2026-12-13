import pandas as pd

from samolet.analytics import score_batch, unknown_value_report
from samolet.config import BATCH_EXAMPLE_PATH
from samolet.pipeline import SamoletPipeline
from samolet.schema import TARGET_COLUMN


def test_example_batch_scores(real_bundle):
    raw = pd.read_csv(BATCH_EXAMPLE_PATH)
    pipeline = SamoletPipeline.from_bundle(real_bundle)
    scored, summary = score_batch(real_bundle.model, pipeline, raw)
    assert summary["rows"] == len(raw)
    assert scored["predicted_price"].gt(0).all()


def test_batch_with_actuals_reports_mape(real_bundle):
    raw = pd.read_csv(BATCH_EXAMPLE_PATH)
    if TARGET_COLUMN not in raw.columns:
        raw[TARGET_COLUMN] = raw["TotalArea"] * 400_000
    pipeline = SamoletPipeline.from_bundle(real_bundle)
    scored, summary = score_batch(real_bundle.model, pipeline, raw)
    assert "error_pct" in scored.columns
    assert "mape" in summary


def test_unknown_value_report_flags_bad_district(real_bundle):
    raw = pd.DataFrame({"District": ["No such district"], "Class": ["Комфорт"]})
    report = unknown_value_report(raw, real_bundle.categorical_values)
    assert report["District"] == ["No such district"]
