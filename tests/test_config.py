from pathlib import Path

import samolet.config as config


def test_paths_are_anchored_to_project_root():
    assert config.PROJECT_ROOT == Path(__file__).resolve().parents[1]
    assert config.MODELS_DIR == config.PROJECT_ROOT / "models"
    assert config.MODEL_METADATA_PATH.name == "model_metadata.joblib"
    assert config.DISTRICT_SUMMARY_PATH.name == "district_summary.csv"
    assert config.TRAIN_REFERENCE_PATH.parent == config.DATA_DIR
