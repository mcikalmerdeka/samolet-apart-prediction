"""Filesystem paths used by the notebook and the Streamlit app.

Keeping paths in one module avoids path arithmetic in views and keeps both
entry points working regardless of the current working directory.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"

CASE_DATA_PATH = DATA_DIR / "case_data.csv"
TRAIN_REFERENCE_PATH = DATA_DIR / "train_reference.csv"
BATCH_EXAMPLE_PATH = DATA_DIR / "batch_example.csv"
TEST_RAW_PATH = DATA_DIR / "test_data_5%_raw.csv"
TEST_PREPROCESSED_PATH = DATA_DIR / "test_data_5%_preprocessed.csv"

MODEL_PATH = MODELS_DIR / "rf_tuned_model.joblib"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.joblib"
FEATURE_ENCODERS_PATH = MODELS_DIR / "feature_encoders.joblib"
SCALERS_PATH = MODELS_DIR / "scalers.joblib"
CATEGORICAL_VALUES_PATH = MODELS_DIR / "categorical_values.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.joblib"
DISTRICT_SUMMARY_PATH = MODELS_DIR / "district_summary.csv"
