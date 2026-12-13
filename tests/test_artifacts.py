from dataclasses import FrozenInstanceError

import pytest

from samolet.artifacts import ArtifactError, ModelBundle, load_bundle, save_bundle


def _bundle():
    return ModelBundle(
        model={"stub": True},
        feature_names=["TotalArea", "District"],
        encoders={"mean_encoder": "stub"},
        scalers={"standard": "stub"},
        categorical_values={"District": ["A", "B"]},
        metadata={
            "schema_version": 1,
            "metrics": {
                "test": {"r2": 0.9},
                "validation": {"r2": 0.88},
            },
            "input_defaults": {"TotalArea": 50.0},
            "input_ranges": {"TotalArea": {"min": 20.0, "max": 100.0}},
            "features": {"selected": ["TotalArea", "District"]},
            "district_count": 2,
        },
    )


def test_save_and_load_roundtrip(tmp_path):
    save_bundle(_bundle(), tmp_path)
    loaded = load_bundle(tmp_path)
    assert loaded.feature_names == ["TotalArea", "District"]
    assert loaded.metadata["metrics"]["test"]["r2"] == 0.9
    assert (tmp_path / "model_metadata.joblib").exists()


def test_missing_artifact_lists_filename(tmp_path):
    save_bundle(_bundle(), tmp_path)
    (tmp_path / "scalers.joblib").unlink()
    with pytest.raises(ArtifactError, match="scalers.joblib"):
        load_bundle(tmp_path)


def test_unknown_schema_version_rejected(tmp_path):
    bundle = _bundle()
    bundle.metadata["schema_version"] = 99
    save_bundle(bundle, tmp_path)
    with pytest.raises(ArtifactError, match="schema_version"):
        load_bundle(tmp_path)


def test_bundle_is_frozen():
    bundle = _bundle()
    with pytest.raises(FrozenInstanceError):
        bundle.feature_names = []


def test_corrupt_artifact_raises_artifact_error(tmp_path):
    save_bundle(_bundle(), tmp_path)
    (tmp_path / "rf_tuned_model.joblib").write_bytes(b"broken")
    with pytest.raises(ArtifactError, match="rf_tuned_model.joblib"):
        load_bundle(tmp_path)


def test_metadata_missing_required_key_rejected(tmp_path):
    bundle = _bundle()
    del bundle.metadata["input_defaults"]
    save_bundle(bundle, tmp_path)
    with pytest.raises(ArtifactError, match="input_defaults"):
        load_bundle(tmp_path)
