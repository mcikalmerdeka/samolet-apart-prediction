"""Versioned model artifact bundle shared by the notebook and the app."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from samolet.config import MODELS_DIR

SCHEMA_VERSION = 1
REQUIRED_METADATA_KEYS = (
    "metrics",
    "input_defaults",
    "input_ranges",
    "features",
    "district_count",
)

MODEL_FILES: dict[str, str] = {
    "model": "rf_tuned_model.joblib",
    "feature_names": "feature_names.joblib",
    "encoders": "feature_encoders.joblib",
    "scalers": "scalers.joblib",
    "categorical_values": "categorical_values.joblib",
    "metadata": "model_metadata.joblib",
}


class ArtifactError(RuntimeError):
    """Raised when a model bundle is incomplete or incompatible."""


@dataclass(frozen=True)
class ModelBundle:
    """Everything the app needs to turn a raw apartment row into a price."""

    model: Any
    feature_names: list[str]
    encoders: dict[str, Any]
    scalers: dict[str, Any]
    categorical_values: dict[str, list[Any]]
    metadata: dict[str, Any]


def save_bundle(bundle: ModelBundle, models_dir: Path = MODELS_DIR) -> None:
    """Write the six joblib model files, metadata last.

    Metadata is written last so a crash leaves an obviously incomplete bundle
    rather than one that loads with a stale contract.
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    ordered = [name for name in MODEL_FILES if name != "metadata"] + ["metadata"]
    for name in ordered:
        joblib.dump(getattr(bundle, name), models_dir / MODEL_FILES[name])


def load_bundle(models_dir: Path = MODELS_DIR) -> ModelBundle:
    """Load the model bundle or raise one actionable ``ArtifactError``."""
    models_dir = Path(models_dir)
    missing = [
        filename
        for filename in MODEL_FILES.values()
        if not (models_dir / filename).exists()
    ]
    if missing:
        raise ArtifactError(
            f"Missing artifacts in {models_dir}: {', '.join(missing)}. "
            "Run the training notebook to regenerate them."
        )

    loaded = {}
    for name, filename in MODEL_FILES.items():
        try:
            loaded[name] = joblib.load(models_dir / filename)
        except Exception as exc:
            raise ArtifactError(
                f"Could not load {filename}: {exc}. "
                "Retrain with the current notebook."
            ) from exc

    metadata = loaded["metadata"]
    schema_version = metadata.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        raise ArtifactError(
            f"Unsupported model schema_version {schema_version!r}; "
            f"expected {SCHEMA_VERSION}. Retrain with the current notebook."
        )

    missing = [key for key in REQUIRED_METADATA_KEYS if key not in metadata]
    if missing:
        raise ArtifactError(
            f"Model metadata is missing required keys: {', '.join(missing)}. "
            "Retrain with the current notebook."
        )
    if "test" not in metadata["metrics"] or "r2" not in metadata["metrics"]["test"]:
        raise ArtifactError(
            "Model metadata is missing metrics.test.r2. "
            "Retrain with the current notebook."
        )
    if not metadata["features"].get("selected"):
        raise ArtifactError(
            "Model metadata is missing features.selected. "
            "Retrain with the current notebook."
        )

    return ModelBundle(**loaded)
