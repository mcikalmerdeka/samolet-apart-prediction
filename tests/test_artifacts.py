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
        metadata={"schema_version": 1, "metrics": {"test": {"r2": 0.9}}},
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
