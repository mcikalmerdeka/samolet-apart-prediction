# SAMOLET Notebook + Streamlit Revamp Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the SAMOLET training notebook on the shared `utils/` package and replace the Gradio app with a four-tab Streamlit app that serves the regenerated model artifacts through one tested pipeline.

**Architecture:** A project package `samolet/` owns the schema, artifact contract, raw-to-model pipeline, analytics, and views. The notebook imports the schema/pipeline/analytics modules to train and save artifacts; the app imports the same modules to load and serve them. `utils/` stays vendored and untouched. `src/` and the Gradio entry point are deleted.

**Tech Stack:** Python 3.14.3, pandas 3.1, scikit-learn 1.10, XGBoost, `utils/` (vendored), Streamlit, Altair, joblib, pytest, nbconvert/nbclient/nbformat.

**Spec:** `docs/superpowers/specs/2026-12-13-samolet-revamp-design.md`

## Global Constraints

- Python `>=3.14.3`; do not lower the floor.
- `utils/` is vendored and read-only. Never edit a file under `utils/`.
- `src/` must not exist after Task 1. No `gradio`, `beautifulsoup4`, or `python-dotenv` imports or dependencies remain.
- Model artifacts are Git LFS-tracked (`*.joblib` per `.gitattributes`).
- No custom CSS or `unsafe_allow_html`; all theming goes through `.streamlit/config.toml`.
- Views are sentence case, Material icons over emojis, no `st.divider()`.
- Every metric shown in the app comes from `models/model_metadata.joblib`; no hardcoded R², RMSE, MAE, or MAPE in views.
- The notebook must execute top-to-bottom from a clean kernel; the committed notebook contains real outputs and real result numbers.
- One logical commit per task. Push the branch at the end of Task 12. Do not merge to `main`.
- PowerShell is the shell. Use `uv run ...` for every Python command.

## Review Focus

These are the failure modes a user will hit first. Each is pinned to a test in the owning task.

1. **Missing required columns in a batch CSV** — the user should see which columns are missing, not a traceback. Tested in Task 4 (`test_missing_required_column_names_it`) and surfaced in Task 10.
2. **Unknown district/class/property type values** — the prediction must stay finite and the batch view must list the unknown values. Tested in Task 4 (`test_unknown_ordinal_uses_default`, `test_unknown_district_still_finite`) and Task 10 (`test_unknown_value_report`).
3. **Zero or negative area/ceiling, floor above total floors** — the form must reject the input with a specific message, and analytics must never divide by zero. Tested in Task 5 (`test_validate_apartment_rejects_impossible_values`, `test_price_per_sqm_rejects_zero_area`) and used in Task 9.
4. **Missing or incompatible artifacts** — the app must show an actionable error instead of a blank page. Tested in Task 3 (`test_missing_artifact_lists_filename`, `test_unknown_schema_version_rejected`) and handled in Task 9's entry point.
5. **Non-numeric values in numeric CSV columns** — values must be coerced/reported, not crash the run. Tested in Task 4 (`test_prepare_input_coerces_non_numeric`).

---

### Task 1: Dependencies and repository cleanup

**Files:**
- Modify: `pyproject.toml`, `uv.lock`, `requirements.txt`, `.gitignore`
- Delete: `src/` (entire directory), `main.py` (Gradio entry point)
- Track: `utils/` (currently untracked)

**Interfaces:**
- Consumes: nothing.
- Produces: an environment where `import streamlit`, `import category_encoders`, `import utils`, and `import joblib` succeed; `src/` and the Gradio entry point are gone.

- [ ] **Step 1: Add runtime and dev dependencies**

```powershell
uv add streamlit category-encoders joblib
uv add --group dev pytest nbconvert nbclient nbformat
uv remove beautifulsoup4 python-dotenv
```

If `uv remove` reports a package is absent from `pyproject.toml`, remove it from `requirements.txt` and continue.

- [ ] **Step 2: Rewrite `requirements.txt`**

Keep one runtime dependency per line, alphabetically: `category-encoders`, `ipykernel`, `joblib`, `matplotlib`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `seaborn`, `statsmodels`, `streamlit`, `tqdm`, `xgboost`. Dev tools stay in `pyproject.toml` only.

- [ ] **Step 3: Update `.gitignore`**

Add `reference_revamp_v2/` and `.pytest_cache/` under the existing sections. Do not ignore `utils/`, `.streamlit/`, `models/`, `data/`, or `docs/`.

- [ ] **Step 4: Delete the legacy code**

```powershell
Remove-Item -Recurse -Force src
Remove-Item -Force main.py
```

- [ ] **Step 5: Verify the environment and Streamlit APIs**

```powershell
uv run python -c "import streamlit as st, category_encoders, joblib, utils; print('streamlit', st.__version__); print('badge', hasattr(st, 'badge')); print('segmented', hasattr(st, 'segmented_control')); print('horizontal', 'horizontal' in __import__('inspect').signature(st.container).parameters)"
```

Expected: the command exits 0 and prints `streamlit <version>` plus `badge True`, `segmented True`, `horizontal True`. If an API is missing, stop and report the version before writing views.

- [ ] **Step 6: Commit**

```powershell
git add pyproject.toml uv.lock requirements.txt .gitignore utils
git add -A -- src main.py
git commit -m "chore: adopt streamlit stack and remove legacy gradio app"
```

---

### Task 2: Project config and schema

**Files:**
- Create: `samolet/__init__.py`, `samolet/config.py`, `samolet/schema.py`
- Test: `tests/test_schema.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `samolet.config`: `PROJECT_ROOT`, `DATA_DIR`, `MODELS_DIR`, `OUTPUT_DIR`, `CASE_DATA_PATH`, `TRAIN_REFERENCE_PATH`, `BATCH_EXAMPLE_PATH`, `TEST_RAW_PATH`, `TEST_PREPROCESSED_PATH`, `MODEL_PATH`, `FEATURE_NAMES_PATH`, `FEATURE_ENCODERS_PATH`, `SCALERS_PATH`, `CATEGORICAL_VALUES_PATH`, `MODEL_METADATA_PATH`, `DISTRICT_SUMMARY_PATH`.
  - `samolet.schema`: `TARGET_COLUMN`, `NUMERIC_COLUMNS`, `CATEGORICAL_COLUMNS`, `ORDINAL_COLUMNS`, `ORDINAL_CATEGORIES`, `NOMINAL_COLUMNS`, `MEAN_ENCODING_COLUMNS`, `MODEL_RAW_FEATURES`, `OPTIONAL_RAW_FEATURES`, `SCALING_CONFIG`, `BASE_SELECTED_FEATURES`, `PROPERTY_TYPE_PREFIX`, `DISTRICT_SUMMARY_COLUMNS`, `FEATURE_LABELS`, `get_feature_definitions()`, `display_feature(name)`.

- [ ] **Step 1: Write the failing tests**

`tests/test_schema.py`:

```python
import samolet.schema as schema


def test_model_and_optional_features_partition_raw_fields():
    raw = set(schema.NUMERIC_COLUMNS) | set(schema.CATEGORICAL_COLUMNS) | {"District"}
    assert set(schema.MODEL_RAW_FEATURES) | set(schema.OPTIONAL_RAW_FEATURES) == raw
    assert not set(schema.MODEL_RAW_FEATURES) & set(schema.OPTIONAL_RAW_FEATURES)
    assert len(schema.MODEL_RAW_FEATURES) == 9
    assert len(schema.OPTIONAL_RAW_FEATURES) == 11


def test_ordinal_categories_match_data_labels():
    assert schema.ORDINAL_CATEGORIES["Class"] == ["Эконом", "Комфорт", "Бизнес", "Элит"]
    assert schema.ORDINAL_CATEGORIES["Finishing"][0] == "Нет данных"
    assert set(schema.ORDINAL_COLUMNS) == set(schema.ORDINAL_CATEGORIES)


def test_scaling_config_covers_every_selected_base_numeric():
    scaled = [col for config in schema.SCALING_CONFIG.values() for col in config["columns"]]
    assert len(scaled) == len(set(scaled))
    assert set(scaled) == set(schema.BASE_SELECTED_FEATURES)


def test_feature_definitions_cover_all_raw_fields_and_target():
    definitions = schema.get_feature_definitions()
    expected = set(schema.NUMERIC_COLUMNS) | set(schema.CATEGORICAL_COLUMNS) | {"District", schema.TARGET_COLUMN}
    assert set(definitions) == expected
    assert all({"description", "data_type", "specific_type"} <= set(meta) for meta in definitions.values())


def test_display_feature_strips_property_type_prefix():
    assert schema.display_feature("PropertyType_2 ккв") == "Property type · 2 ккв"
    assert schema.display_feature("District") == "District"
```

`tests/test_config.py`:

```python
from pathlib import Path
import samolet.config as config


def test_paths_are_anchored_to_project_root():
    assert config.PROJECT_ROOT == Path(__file__).resolve().parents[1]
    assert config.MODELS_DIR == config.PROJECT_ROOT / "models"
    assert config.MODEL_METADATA_PATH.name == "model_metadata.joblib"
    assert config.DISTRICT_SUMMARY_PATH.name == "district_summary.csv"
    assert config.TRAIN_REFERENCE_PATH.parent == config.DATA_DIR
```

- [ ] **Step 2: Run the tests to verify they fail**

```powershell
uv run pytest tests/test_schema.py tests/test_config.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'samolet'`.

- [ ] **Step 3: Implement the package**

`samolet/__init__.py` contains only a docstring and `__version__ = "3.0"`.

`samolet/config.py` derives every path from `Path(__file__).resolve().parents[1]` exactly as listed in the Interfaces block.

`samolet/schema.py`:

```python
TARGET_COLUMN = "TotalCost"
NUMERIC_COLUMNS = ["FloorsTotal", "Phase", "Floor", "CeilingHeight", "TotalArea",
                   "AreaWithoutBalcony", "LivingArea", "KitchenArea", "HallwayArea"]
CATEGORICAL_COLUMNS = ["Class", "BuildingType", "PropertyType", "PropertyCategory",
                       "Apartments", "Finishing", "ApartmentOption", "Mortgage",
                       "Subsidies", "Layout"]
ORDINAL_COLUMNS = ["Class", "Finishing"]
ORDINAL_CATEGORIES = {
    "Class": ["Эконом", "Комфорт", "Бизнес", "Элит"],
    "Finishing": ["Нет данных", "Без отделки", "Подчистовая", "Чистовая",
                  "С мебелью (частично)", "С мебелью"],
}
NOMINAL_COLUMNS = ["BuildingType", "PropertyType", "PropertyCategory", "Apartments",
                   "ApartmentOption", "Mortgage", "Subsidies", "Layout"]
MEAN_ENCODING_COLUMNS = ["District"]
MODEL_RAW_FEATURES = ["TotalArea", "FloorsTotal", "Phase", "Floor", "CeilingHeight",
                      "Class", "Finishing", "District", "PropertyType"]
OPTIONAL_RAW_FEATURES = [col for col in NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + ["District"]
                         if col not in MODEL_RAW_FEATURES]
SCALING_CONFIG = {
    "minmax": {"columns": ["Class", "Phase", "Finishing"]},
    "standard": {"columns": ["TotalArea", "CeilingHeight", "FloorsTotal", "District"]},
}
BASE_SELECTED_FEATURES = ["TotalArea", "Class", "CeilingHeight", "FloorsTotal", "Phase",
                          "Finishing", "District"]
PROPERTY_TYPE_PREFIX = "PropertyType_"
DISTRICT_SUMMARY_COLUMNS = ["District", "listings", "median_price",
                            "median_price_per_sqm", "median_area", "dominant_class"]
```

`FEATURE_LABELS` maps every model raw field and selected base feature to a readable label (`TotalArea` → `Total area`, `FloorsTotal` → `Floors total`, `CeilingHeight` → `Ceiling height`, `PropertyType` → `Property type`, etc.). `display_feature` returns `f"Property type · {name.removeprefix(PROPERTY_TYPE_PREFIX)}"` for property type dummies and `FEATURE_LABELS.get(name, name)` otherwise. `get_feature_definitions()` returns the 20 raw fields plus the target with the three metadata keys, using the descriptions from the old notebook's feature table (area in m², floor counts, `Class` = property class, `District` = Moscow district/location, `TotalCost` = apartment price in RUB).

- [ ] **Step 4: Run the tests to verify they pass**

```powershell
uv run pytest tests/test_schema.py tests/test_config.py -v
```

Expected: 6 passed.

- [ ] **Step 5: Commit**

```powershell
git add samolet/__init__.py samolet/config.py samolet/schema.py tests/test_schema.py tests/test_config.py
git commit -m "feat: add samolet config and schema contract"
```

---

### Task 3: Artifact bundle

**Files:**
- Create: `samolet/artifacts.py`, `tests/test_artifacts.py`
- Test: `tests/test_artifacts.py`

**Interfaces:**
- Consumes: `samolet.config.MODELS_DIR`; `samolet.schema` constants.
- Produces:
  - `ArtifactError(RuntimeError)`
  - `MODEL_FILES: dict[str, str]` mapping metadata key → filename
  - `ModelBundle` frozen dataclass with fields `model`, `feature_names`, `encoders`, `scalers`, `categorical_values`, `metadata`
  - `load_bundle(models_dir: Path = MODELS_DIR) -> ModelBundle`
  - `save_bundle(bundle: ModelBundle, models_dir: Path = MODELS_DIR) -> None`

- [ ] **Step 1: Write the failing tests**

`tests/test_artifacts.py`:

```python
from dataclasses import FrozenInstanceError
from pathlib import Path

import joblib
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
```

- [ ] **Step 2: Run the tests to verify they fail**

```powershell
uv run pytest tests/test_artifacts.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'samolet.artifacts'`.

- [ ] **Step 3: Implement `samolet/artifacts.py`**

`MODEL_FILES` must be:

```python
MODEL_FILES = {
    "model": "rf_tuned_model.joblib",
    "feature_names": "feature_names.joblib",
    "encoders": "feature_encoders.joblib",
    "scalers": "scalers.joblib",
    "categorical_values": "categorical_values.joblib",
    "metadata": "model_metadata.joblib",
}
```

`save_bundle` creates `models_dir`, then writes each attribute with `joblib.dump` using the mapped filename. Write `metadata` last so a partially written bundle is obvious.

`load_bundle` checks every filename exists before loading anything; missing files are collected and raised as `ArtifactError("Missing artifacts in <dir>: a.joblib, b.joblib")`. It loads the six joblib files, reads `metadata["schema_version"]`, and raises `ArtifactError("Unsupported model schema_version 99; expected 1")` for any value other than `1`. It returns the frozen `ModelBundle`.

- [ ] **Step 4: Run the tests to verify they pass**

```powershell
uv run pytest tests/test_artifacts.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Commit**

```powershell
git add samolet/artifacts.py tests/test_artifacts.py
git commit -m "feat: add versioned model artifact bundle"
```

---

### Task 4: Shared inference pipeline

**Files:**
- Create: `samolet/pipeline.py`, `tests/conftest.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `utils.feature_encoding`, `utils.feature_scaling`; `samolet.schema`; `samolet.artifacts.ModelBundle`.
- Produces:
  - `SamoletPipeline(encoders, scalers, feature_names, metadata)` frozen dataclass
  - `SamoletPipeline.from_bundle(bundle: ModelBundle) -> SamoletPipeline`
  - `SamoletPipeline.prepare_input(raw: pd.DataFrame) -> pd.DataFrame`
  - `SamoletPipeline.transform(raw: pd.DataFrame) -> pd.DataFrame`
  - `apply_outlier_bounds(data: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame`
  - `build_input_defaults(train_reference: pd.DataFrame) -> dict[str, object]`

- [ ] **Step 1: Write the failing tests**

`tests/conftest.py` provides:

- `raw_frame()`: 80 rows, all 20 raw columns + `TotalCost`. Districts `["A", "B", "C"]`, classes from `ORDINAL_CATEGORIES["Class"]`, finishing from `ORDINAL_CATEGORIES["Finishing"]`, property types `["2 ккв", "3 ккв", "Студия"]`. Deterministic with `np.random.default_rng(42)`.
- `fitted_artifacts(raw_frame, tmp_path)`: fits `feature_encoding` on `raw_frame.drop(columns=[TARGET_COLUMN])` with `ordinal_columns`, `nominal_columns`, `mean_encoding_columns`, `ordinal_categories`, `target=raw_frame[TARGET_COLUMN]`; derives `feature_names = BASE_SELECTED_FEATURES + [c for c in encoded.columns if c.startswith(PROPERTY_TYPE_PREFIX)]`; calls `feature_scaling(encoded[feature_names], scaling_config=SCALING_CONFIG)`; builds metadata with `features.scaling_config`, `input_defaults=build_input_defaults(raw_frame)`, and `input_ranges` from `raw_frame[NUmerical...]`; fits `RandomForestRegressor(n_estimators=10, random_state=42)`.
- `bundle` and `pipeline` fixtures built from those artifacts. The bundle's `categorical_values` must include every categorical column plus `District`, derived from the training frame, so unknown-value tests have a complete reference.

`tests/test_pipeline.py`:

```python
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
    raw.loc[raw.index[0], "TotalArea"] = "not a number"
    prepared = pipeline.prepare_input(raw)
    assert isinstance(prepared.loc[raw.index[0], "TotalArea"], (int, float, np.floating))
    assert np.isfinite(prepared.loc[raw.index[0], "TotalArea"])


def test_unknown_ordinal_uses_default(pipeline, raw_frame, bundle):
    raw = raw_frame[MODEL_RAW_FEATURES].head(1).copy()
    raw["Class"] = "Unknown class"
    prepared = pipeline.prepare_input(raw)
    assert prepared.loc[prepared.index[0], "Class"] == bundle.metadata["input_defaults"]["Class"]
    assert np.isfinite(pipeline.transform(raw).to_numpy(dtype=float)).all()


def test_unknown_district_still_finite(pipeline, raw_frame):
    raw = raw_frame[MODEL_RAW_FEATURES].head(1).copy()
    raw["District"] = "Never seen district"
    assert np.isfinite(pipeline.transform(raw).to_numpy(dtype=float)).all()


def test_apply_outlier_bounds():
    data = pd.DataFrame({"TotalArea": [10.0, 50.0, 200.0], "Other": [1, 2, 3]})
    summary = pd.DataFrame({"Column Name": ["TotalArea"], "Lower Limit": [20.0], "Upper Limit": [100.0]})
    assert list(apply_outlier_bounds(data, summary)["Other"]) == [2]


def test_build_input_defaults_uses_median_and_mode(raw_frame):
    defaults = build_input_defaults(raw_frame)
    assert defaults["TotalArea"] == pytest.approx(raw_frame["TotalArea"].median())
    assert defaults["District"] in set(raw_frame["District"])
    assert set(defaults) == set(MODEL_RAW_FEATURES) | set(OPTIONAL_RAW_FEATURES)
```

- [ ] **Step 2: Run the tests to verify they fail**

```powershell
uv run pytest tests/test_pipeline.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'samolet.pipeline'`.

- [ ] **Step 3: Implement `samolet/pipeline.py`**

`prepare_input` must:

1. Check every `MODEL_RAW_FEATURES` column is present; raise `ValueError(f"Missing required columns: {', '.join(missing)}")`.
2. Copy the frame, `pd.to_numeric(..., errors="coerce")` every `NUMERIC_COLUMNS` column that exists.
3. Add every `OPTIONAL_RAW_FEATURES` column from `metadata["input_defaults"]` when absent.
4. Fill missing numerics with the defaults; fill missing categoricals (including `District`) with the defaults after `astype("string").str.strip()`.
5. Replace unknown values in `ORDINAL_COLUMNS` with the corresponding default before encoding.

`transform` runs `prepare_input`, then `feature_encoding(..., ordinal_columns=ORDINAL_COLUMNS, nominal_columns=NOMINAL_COLUMNS, mean_encoding_columns=MEAN_ENCODING_COLUMNS, ordinal_categories=ORDINAL_CATEGORIES, encoders=self.encoders, handle_unknown="ignore")`, `reindex(columns=self.feature_names, fill_value=0)`, then `feature_scaling(..., scaling_config=self.metadata["features"]["scaling_config"], scaler=self.scalers)`, and returns `float` dtype in `feature_names` order.

`apply_outlier_bounds` iterates the summary rows (`Column Name`, `Lower Limit`, `Upper Limit`), keeps rows where the value is NaN or inside the bounds, and returns `data.loc[mask]`.

`build_input_defaults` returns a dict keyed by all raw fields: numeric medians as `float`, categorical values as the first mode as `str`.

`from_bundle` returns `cls(bundle.encoders, bundle.scalers, bundle.feature_names, bundle.metadata)`.

- [ ] **Step 4: Run the tests to verify they pass**

```powershell
uv run pytest tests/test_pipeline.py -v
```

Expected: 8 passed.

- [ ] **Step 5: Commit**

```powershell
git add samolet/pipeline.py tests/conftest.py tests/test_pipeline.py
git commit -m "feat: add shared raw-to-model inference pipeline"
```

---

### Task 5: Analytics

**Files:**
- Create: `samolet/analytics.py`, `tests/test_analytics.py`

**Interfaces:**
- Consumes: `samolet.schema`, `samolet.pipeline.SamoletPipeline`.
- Produces:
  - `flatten_metrics(eval_result: dict) -> dict[str, float]`
  - `price_interval(model, model_input, lower: int = 10, upper: int = 90) -> tuple[float, float]`
  - `price_per_sqm(price: float, area: float) -> float`
  - `district_context(district: str, district_summary: pd.DataFrame) -> dict | None`
  - `sensitivity_table(model, pipeline, raw_row: pd.DataFrame, defaults: dict, top_n: int = 6) -> pd.DataFrame`
  - `score_batch(model, pipeline, raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]`
  - `evaluate_test_frame(model, test_preprocessed: pd.DataFrame) -> dict[str, float]`
  - `error_by_price_band(test_preprocessed: pd.DataFrame, predictions: np.ndarray, n_bands: int = 4) -> pd.DataFrame`
  - `district_benchmarks(district_summary: pd.DataFrame, top_n: int = 15, metric: str = "median_price_per_sqm") -> pd.DataFrame`
  - `unknown_value_report(raw: pd.DataFrame, categorical_values: dict[str, list]) -> dict[str, list[str]]`
  - `validate_apartment(area: float, ceiling: float, floor: int, floors_total: int) -> list[str]`

- [ ] **Step 1: Write the failing tests**

`tests/test_analytics.py`:

```python
import numpy as np
import pandas as pd
import pytest

from samolet.analytics import (
    district_benchmarks, district_context, error_by_price_band, flatten_metrics,
    price_interval, price_per_sqm, score_batch, sensitivity_table, evaluate_test_frame,
    unknown_value_report, validate_apartment,
)
from samolet.schema import TARGET_COLUMN


def test_flatten_metrics_reads_single_run_and_cv():
    raw = {
        "r2": {"test": 0.9, "train": 0.95},
        "rmse": {"test": 100.0, "train": 50.0},
        "mae": {"test": 70.0, "train": 40.0},
        "mape": {"test": 0.05, "train": 0.03},
        "mse": {"test": 10_000.0, "train": 2_500.0},
        "cv": {"r2": {"test_mean": 0.88, "test_std": 0.01, "train_mean": 0.9, "train_std": 0.01}},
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


def test_district_context_and_benchmarks():
    summary = pd.DataFrame({
        "District": ["A", "B"], "listings": [10, 5],
        "median_price": [5_000_000, 8_000_000],
        "median_price_per_sqm": [100_000, 200_000],
        "median_area": [50.0, 40.0], "dominant_class": ["Комфорт", "Бизнес"],
    })
    assert district_context("A", summary)["listings"] == 10
    assert district_context("Z", summary) is None
    assert list(district_benchmarks(summary, top_n=1)["District"]) == ["B"]


def test_sensitivity_table_is_finite(bundle, pipeline, raw_frame):
    raw = raw_frame.head(1)
    table = sensitivity_table(bundle.model, pipeline, raw, bundle.metadata["input_defaults"])
    assert {"feature", "label", "delta"} <= set(table.columns)
    assert np.isfinite(table["delta"]).all()


def test_score_batch_adds_predictions_and_summary(bundle, pipeline, raw_frame):
    raw = raw_frame.head(6)
    scored, summary = score_batch(bundle.model, pipeline, raw)
    assert len(scored) == 6
    assert {"predicted_price", "price_per_sqm"} <= set(scored.columns)
    assert summary["rows"] == 6


def test_unknown_value_report_lists_only_unknowns(bundle):
    raw = pd.DataFrame({"District": ["A", "Z"], "Class": ["Комфорт", "???"], "TotalArea": [50, 60]})
    report = unknown_value_report(raw, bundle.categorical_values)
    assert report["District"] == ["Z"]
    assert report["Class"] == ["???"]


def test_error_by_price_band_covers_all_rows(bundle):
    test_frame = pd.DataFrame({
        "TotalArea": [50.0] * 8, "District": [100.0] * 8,
        TARGET_COLUMN: [1_000_000 * i for i in range(1, 9)],
    })
    predictions = np.array([1_100_000 * i for i in range(1, 9)])
    bands = error_by_price_band(test_frame, predictions, n_bands=2)
    assert bands["listings"].sum() == 8
```

`evaluate_test_frame` is covered by the real-artifact test in Task 8; in this task add:

```python
def test_evaluate_test_frame_returns_finite(bundle):
    import pandas as pd
    frame = pd.DataFrame({name: [0.0] for name in bundle.feature_names})
    frame = pd.concat([frame] * 4, ignore_index=True)
    frame[TARGET_COLUMN] = [1_000_000.0, 2_000_000.0, 3_000_000.0, 4_000_000.0]
    metrics = evaluate_test_frame(bundle.model, frame)
    assert np.isfinite(list(metrics.values())).all()
```

- [ ] **Step 2: Run the tests to verify they fail**

```powershell
uv run pytest tests/test_analytics.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'samolet.analytics'`.

- [ ] **Step 3: Implement `samolet/analytics.py`**

- `flatten_metrics` reads `r2`, `rmse`, `mae`, `mape`, `mse` from the single-run `"test"` nodes and optionally `cv_<metric>_mean` / `cv_<metric>_std` for `r2`, `rmse`, `mae`, `mape`. Missing keys are skipped.
- `price_interval` stacks `tree.predict(model_input.to_numpy())[0]` for `model.estimators_` and returns the requested percentiles.
- `price_per_sqm` raises `ValueError("area must be greater than 0")` for `area <= 0`.
- `district_context` matches the `District` column exactly and returns a dict of the remaining summary fields, or `None`.
- `sensitivity_table` iterates `MODEL_RAW_FEATURES`, replaces one field at a time with `defaults[field]`, transforms, predicts, and records `delta = baseline - counterfactual`; output columns `feature`, `label`, `input`, `default`, `delta`, sorted by `delta.abs()` descending and truncated to `top_n`.
- `score_batch` transforms, predicts, computes `price_per_sqm`, `interval_low`, `interval_high` per row, adds `error_pct` when `TARGET_COLUMN` exists, and returns `(scored, summary)` with `rows`, `median_price`, `total_value`, and `mape` when available.
- `evaluate_test_frame` predicts on `test_preprocessed[model.feature_names_in_]`, compares with `TARGET_COLUMN`, and returns `r2`, `rmse`, `mae`, `mape`.
- `error_by_price_band` uses `pd.qcut` on the actual target with `duplicates="drop"`, then groups to `price_band`, `listings`, `mae`, `mape`, `median_actual`.
- `district_benchmarks` drops rows with a missing metric, sorts descending, and returns the top `top_n`.
- `unknown_value_report` compares stripped string values against `categorical_values` for every categorical column present in both, and includes only non-empty differences.
- `validate_apartment` returns human-readable strings for area `<= 0`, ceiling `<= 0`, floor `< 0`, floors total `< 1`, and floor `> floors total`; returns `[]` otherwise.

- [ ] **Step 4: Run the tests to verify they pass**

```powershell
uv run pytest tests/test_analytics.py -v
```

Expected: 10 passed.

- [ ] **Step 5: Commit**

```powershell
git add samolet/analytics.py tests/test_analytics.py
git commit -m "feat: add pricing analytics and prediction explanations"
```

---

### Task 6: Chart and formatting helpers

**Files:**
- Create: `samolet/ui.py`, `tests/test_ui.py`

**Interfaces:**
- Consumes: `altair`, `pandas`, `numpy`; `samolet.schema`.
- Produces:
  - `fmt_rub(value) -> str`, `fmt_rub_compact(value) -> str`, `fmt_percent(value, digits=1) -> str`, `fmt_sqm(value) -> str`
  - `price_vs_actual_chart(frame) -> alt.Chart`
  - `residual_chart(frame) -> alt.Chart`
  - `importance_chart(table, value_col="importance", label_col="label") -> alt.Chart`
  - `sensitivity_chart(table) -> alt.Chart`
  - `district_benchmark_chart(table, metric="median_price_per_sqm") -> alt.Chart`
  - `distribution_chart(frame, column, bin_count=30) -> alt.Chart`
  - `error_band_chart(table) -> alt.Chart`
  - `class_mix_chart(frame) -> alt.Chart`

- [ ] **Step 1: Write the failing tests**

`tests/test_ui.py`:

```python
import altair as alt
import pandas as pd

from samolet.ui import (
    class_mix_chart, distribution_chart, district_benchmark_chart, error_band_chart,
    fmt_percent, fmt_rub, fmt_rub_compact, fmt_sqm, importance_chart,
    price_vs_actual_chart, residual_chart, sensitivity_chart,
)


def test_formatters():
    assert fmt_rub(1_234_567) == "1,234,567 ₽"
    assert fmt_rub_compact(12_345_678) == "₽ 12.35M"
    assert fmt_percent(0.9786) == "97.9%"
    assert fmt_sqm(54.3) == "54.3 m²"


def test_charts_serialise():
    frame = pd.DataFrame({"actual": [1.0, 2.0], "predicted": [1.1, 1.9],
                          "residual": [0.1, -0.1], "column": [1.0, 2.0],
                          "District": ["A", "B"], "median_price_per_sqm": [1.0, 2.0],
                          "price_band": ["low", "high"], "mape": [0.1, 0.2],
                          "Class": ["Комфорт", "Бизнес"]})
    chart = price_vs_actual_chart(frame)
    assert chart.to_dict()
    assert residual_chart(frame).to_dict()
    assert importance_chart(pd.DataFrame({"label": ["A"], "importance": [0.5]})).to_dict()
    assert sensitivity_chart(pd.DataFrame({"label": ["A"], "delta": [0.5]})).to_dict()
    assert district_benchmark_chart(frame).to_dict()
    assert distribution_chart(frame, "column").to_dict()
    assert error_band_chart(frame).to_dict()
    assert class_mix_chart(frame).to_dict()
    assert isinstance(chart, (alt.Chart, alt.LayerChart))
```

- [ ] **Step 2: Run the tests to verify they fail**

```powershell
uv run pytest tests/test_ui.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'samolet.ui'`.

- [ ] **Step 3: Implement `samolet/ui.py`**

Formatting rules:

- `fmt_rub`: `f"{value:,.0f} ₽"`.
- `fmt_rub_compact`: `>= 1e6` → `₽ {value/1e6:.2f}M`; `>= 1e3` → `₽ {value/1e3:.0f}K`; otherwise `₽ {value:,.0f}`.
- `fmt_percent`: `f"{value * 100:.{digits}f}%"`.
- `fmt_sqm`: `f"{value:,.1f} m²"`.

Chart rules:

- Use the categorical palette `["#C2410C", "#1F3A5F", "#B08D57", "#0F766E", "#9A3412", "#475569", "#A16207"]`.
- `price_vs_actual_chart`: scatter of `actual` vs `predicted` plus a dashed 45° rule; axis titles in RUB.
- `residual_chart`: `predicted` vs `residual` with a zero rule.
- `importance_chart`: horizontal bars sorted by `value_col`, label column on the y-axis.
- `sensitivity_chart`: horizontal bars coloured positive `#0F766E`, negative `#C2410C`.
- `district_benchmark_chart`: horizontal bars of the metric by `District`, sorted descending.
- `distribution_chart`: histogram of `column`.
- `error_band_chart`: bars of `mape` by `price_band`.
- `class_mix_chart`: counts by `Class`.
- Every chart sets `height` and `width="container"` where Altair supports it, and includes tooltips.

- [ ] **Step 4: Run the tests to verify they pass**

```powershell
uv run pytest tests/test_ui.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Commit**

```powershell
git add samolet/ui.py tests/test_ui.py
git commit -m "feat: add chart and price formatting helpers"
```

---

### Task 7: Rebuild and execute the notebook

**Files:**
- Replace: `notebook.ipynb`
- Generate: `models/rf_tuned_model.joblib`, `models/feature_names.joblib`, `models/feature_encoders.joblib`, `models/scalers.joblib`, `models/categorical_values.joblib`, `models/model_metadata.joblib`, `models/district_summary.csv`
- Generate: `data/train_reference.csv`, `data/batch_example.csv`, `data/test_data_5%_raw.csv`, `data/test_data_5%_preprocessed.csv`
- Generate: `output/gini_importance.png`, `output/permutation_importance.png`
- Temp only: `C:\Users\Cikal Merdeka\AppData\Local\Temp\opencode\build_samolet_notebook.py`, `...\update_notebook_markdown.py`

**Interfaces:**
- Consumes: `samolet.schema`, `samolet.pipeline`, `samolet.analytics`, `samolet.artifacts`, `utils`.
- Produces: the artifact contract in spec §7; `model_metadata.joblib` keys exactly as spec §7.

- [ ] **Step 1: Write the notebook builder in temp**

Build the ~45-cell notebook from spec §8 using `nbformat.v4.new_markdown_cell` / `new_code_cell`. Do not hand-edit notebook JSON. Use these deterministic markdown result tokens so the final numbers can be injected after execution: `{{TRAIN_ROWS}}`, `{{TEST_ROWS}}`, `{{DISTRICT_COUNT}}`, `{{VAL_R2}}`, `{{TEST_R2}}`, `{{TEST_RMSE}}`, `{{TEST_MAE}}`, `{{TEST_MAPE}}`, `{{BEST_CV_R2}}`, `{{BEST_PARAMS}}`, `{{TUNING_SECONDS}}`, `{{TOP_GINI}}`, `{{TOP_PERM}}`.

The code cells must follow spec §8 exactly, with these concrete decisions:

- Imports: `pandas`, `numpy`, `matplotlib.pyplot`, `seaborn`, `warnings`, `Path`, `joblib`, `nbformat` not needed in the notebook, `display` from `IPython.display` (optional).
- `from utils import check_data_information, plot_dynamic_hisplots_kdeplots, describe_numerical_combined, identify_distribution_types, plot_dynamic_countplot, describe_categorical_combined, filter_outliers, plot_dynamic_boxplots_violinplots, feature_encoding, feature_scaling, calculate_correlation_tabular, calculate_vif, calculate_feature_importance, eval_regression, compare_cv_metrics, tune_single_model`.
- `from samolet.schema import (...)` all constants used.
- `from samolet.pipeline import apply_outlier_bounds, build_input_defaults, SamoletPipeline`.
- `from samolet.artifacts import ModelBundle, save_bundle, load_bundle`.
- `from samolet.analytics import flatten_metrics`.
- Cleaning rule: drop rows where `Floor < 0` or `TotalCost <= 0` or `CeilingHeight <= 0`; print the three counts before removal.
- Split: `train_test_split(..., test_size=0.25, random_state=42, stratify=X_raw["Class"])`, then `test_size=0.2` on the temp split; save raw test immediately.
- Outliers: `filter_outliers(df_train, columns=numerical_features + [target], method="iqr", threshold=1.5, detect_only=True)`; remove on train; apply bounds to validation with `apply_outlier_bounds`.
- Encoding: `feature_encoding(data=X_train_clean.copy(), ordinal_columns=ORDINAL_COLUMNS, nominal_columns=NOMINAL_COLUMNS, mean_encoding_columns=MEAN_ENCODING_COLUMNS, ordinal_categories=ORDINAL_CATEGORIES, target=y_train_clean, mean_target_type="continuous", mean_smooth="auto", mean_cv=5, handle_unknown="ignore")`; transform validation/test with `encoders=encoders`.
- Feature selection: `selected_cols = BASE_SELECTED_FEATURES + [c for c in X_train_encoded.columns if c.startswith(PROPERTY_TYPE_PREFIX)]`; validate with 3-fold `cross_val_score(LinearRegression(), X_train_encoded[selected_cols], y_train_clean, cv=3, scoring="r2")` vs the full encoded matrix; print both means and keep the reduced set only if `full_mean - selected_mean <= 0.01`. If it fails, use all encoded columns and record that decision in the markdown.
- Scaling: `feature_scaling(X_train_selected.copy(), scaling_config=SCALING_CONFIG)`, transform validation/test with `scaler=scalers`.
- Baselines: `LinearRegression`, `KNeighborsRegressor`, `DecisionTreeRegressor(random_state=42)`, `RandomForestRegressor(random_state=42)`, `XGBRegressor(random_state=42)`; evaluate with `eval_regression(model=..., X_train=X_train_scaled, y_train=y_train_clean, X_test=X_val_scaled, y_test=y_val_clean, plot_predicted_vs_actual=True, plot_residuals=False, plot_residuals_dist=False, n_splits=3, n_repeats=1, display=False)`.
- Tuning benchmark: time `RandomForestRegressor(n_estimators=200, random_state=42).fit(X_train_scaled, y_train_clean)` once; choose `n_iter = max(10, min(30, int(600 / fit_seconds)))` and print the choice.
- Tuning: `tune_single_model("randomforest", X_train=X_train_scaled, y_train=y_train_clean, X_test=X_val_scaled, y_test=y_val_clean, search_method="random", n_iter=n_iter, n_splits=3, n_repeats=1, scoring="r2", display=True, plot_validation_curves=False, plot_learning_curves=False, progress_bar=True)`; capture `best_score_` and `best_params_`.
- Final model: strip `rf__` from `best_params_`, create `RandomForestRegressor(random_state=42, **params)`, fit on `X_train_scaled, y_train_clean`, evaluate on validation and test with `eval_regression(..., n_splits=3, n_repeats=1)`.
- Interpretability: Gini table sorted descending, plot top 15 and save `output/gini_importance.png` at 150 dpi; permutation importance on `X_val_scaled, y_val_clean` with `n_repeats=10, random_state=42, scoring="r2", n_jobs=-1`, plot top 15 with error bars and save `output/permutation_importance.png`.
- Artifacts: build `metadata` with every key from spec §7; `input_defaults=build_input_defaults(train_frame)`; `input_ranges` from `X_train_raw` numeric min/max as floats; `district_summary` with `DISTRICT_SUMMARY_COLUMNS` (`groupby("District")`, listings, medians, dominant class); `train_reference = df_train.sample(n=min(5000, len(df_train)), random_state=42)` saved to CSV; `batch_example = X_test_raw.head(20).copy()` saved to CSV.
- Metadata `metrics` uses `flatten_metrics(...)` for validation and test; include `cv_r2_mean` and `cv_r2_std`.
- Metadata `importance.gini` is a list of `{"feature": ..., "importance": float}`; `importance.permutation` is a list of `{"feature": ..., "importance_mean": float, "importance_std": float}`.
- Save with `save_bundle(ModelBundle(...))`.
- Final cell reloads with `load_bundle`, builds `SamoletPipeline`, transforms `df_test_raw.head(1)[MODEL_RAW_FEATURES]`, predicts, and asserts `np.allclose` against the preprocessed row prediction; print both.

- [ ] **Step 2: Generate the notebook and run the timing benchmark**

```powershell
uv run python "$env:TEMP\build_samolet_notebook.py"
uv run python -c "import time, pandas as pd, joblib; from sklearn.ensemble import RandomForestRegressor; X=pd.read_csv('data/case_data.csv', low_memory=False).select_dtypes('number').fillna(0).head(15000); y=X.pop('TotalCost'); t=time.time(); RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X,y); print('fit_seconds', round(time.time()-t,2))"
```

Record the measured fit time and the resulting `n_iter`. Expected: a positive integer between 10 and 30.

- [ ] **Step 3: Execute the notebook headlessly**

```powershell
uv run jupyter nbconvert --to notebook --execute --inplace notebook.ipynb --ExecutePreprocessor.timeout=3600
```

Run this in the background if it exceeds two minutes. Expected: `[NbConvertApp] Writing ... bytes to notebook.ipynb` with no traceback.

- [ ] **Step 4: Inspect and fix failures**

If a cell fails, read its traceback, patch the builder in temp, regenerate, and re-execute. Never patch only the `.ipynb` JSON. Repeat until the run is clean.

- [ ] **Step 5: Inject the real result numbers**

Write `update_notebook_markdown.py` in temp. It loads `models/model_metadata.joblib`, builds the token map, reads the executed notebook with `nbformat`, replaces tokens in every markdown cell, asserts no `{{` token remains, and writes the notebook. Metrics come from `metadata["metrics"]["validation"]` and `["test"]`; top features come from `metadata["importance"]["permutation"][:3]` and `["gini"][:3]`. Re-run only this script; do not re-execute the notebook.

- [ ] **Step 6: Verify the artifact contract and parity**

```powershell
uv run python -c "from samolet.artifacts import load_bundle; from samolet.pipeline import SamoletPipeline; import pandas as pd, numpy as np; b=load_bundle(); p=SamoletPipeline.from_bundle(b); raw=pd.read_csv('data/test_data_5%_raw.csv').head(1); pre=pd.read_csv('data/test_data_5%_preprocessed.csv').head(1); a=b.model.predict(p.transform(raw))[0]; c=b.model.predict(pre[b.feature_names])[0]; print('raw', a, 'pre', c, 'equal', np.allclose(a,c)); print('metadata keys', sorted(b.metadata))"
```

Expected: `equal True` and all spec §7 metadata keys printed.

- [ ] **Step 7: Commit the notebook and artifacts**

```powershell
git add notebook.ipynb models data output
git commit -m "feat: rebuild training notebook on shared utils and refresh model artifacts"
```

---

### Task 8: Real-artifact contract tests

**Files:**
- Modify: `tests/test_artifacts.py`, `tests/test_pipeline.py`, `tests/conftest.py` (add the module-scoped `real_bundle` fixture)
- Create: `tests/test_real_artifacts.py`

**Interfaces:**
- Consumes: the artifacts from Task 7; `samolet.artifacts`, `samolet.pipeline`, `samolet.analytics`, `samolet.config`.
- Produces: tests that fail if the notebook's artifact contract drifts from the app's expectations.

- [ ] **Step 1: Write the failing tests**

`tests/test_real_artifacts.py` imports the shared fixture from `tests/conftest.py`:

```python
import numpy as np
import pandas as pd
import pytest

from samolet.analytics import evaluate_test_frame
from samolet.config import BATCH_EXAMPLE_PATH, DISTRICT_SUMMARY_PATH, TEST_PREPROCESSED_PATH, TEST_RAW_PATH
from samolet.pipeline import SamoletPipeline
from samolet.schema import DISTRICT_SUMMARY_COLUMNS, MODEL_RAW_FEATURES, TARGET_COLUMN
```

Add to `tests/conftest.py`:

```python
from samolet.artifacts import load_bundle

@pytest.fixture(scope="session")
def real_bundle():
    return load_bundle()
```


def test_metadata_contract(real_bundle):
    meta = real_bundle.metadata
    assert meta["schema_version"] == 1
    assert len(real_bundle.feature_names) == len(meta["features"]["selected"])
    assert real_bundle.feature_names == meta["features"]["selected"]
    assert meta["metrics"]["test"]["r2"] > 0
    assert meta["district_count"] == real_bundle.categorical_values["District"].__len__()


def test_district_summary_contract(real_bundle):
    summary = pd.read_csv(DISTRICT_SUMMARY_PATH)
    assert list(summary.columns) == DISTRICT_SUMMARY_COLUMNS
    assert len(summary) == real_bundle.metadata["district_count"]


def test_raw_and_preprocessed_rows_predict_identically(real_bundle):
    raw = pd.read_csv(TEST_RAW_PATH).head(1)
    pre = pd.read_csv(TEST_PREPROCESSED_PATH).head(1)
    pipeline = SamoletPipeline.from_bundle(real_bundle)
    raw_pred = real_bundle.model.predict(pipeline.transform(raw[MODEL_RAW_FEATURES]))[0]
    pre_pred = real_bundle.model.predict(pre[real_bundle.feature_names])[0]
    assert np.allclose(raw_pred, pre_pred)


def test_evaluate_test_frame_match_metadata(real_bundle):
    pre = pd.read_csv(TEST_PREPROCESSED_PATH)
    metrics = evaluate_test_frame(real_bundle.model, pre)
    assert metrics["r2"] == pytest.approx(real_bundle.metadata["metrics"]["test"]["r2"], abs=1e-6)


def test_batch_example_scores(real_bundle):
    raw = pd.read_csv(BATCH_EXAMPLE_PATH)
    pipeline = SamoletPipeline.from_bundle(real_bundle)
    predictions = real_bundle.model.predict(pipeline.transform(raw[MODEL_RAW_FEATURES]))
    assert len(predictions) == len(raw)
    assert np.isfinite(predictions).all()
```

- [ ] **Step 2: Run the tests to verify they fail**

```powershell
uv run pytest tests/test_real_artifacts.py -v
```

Expected: FAIL if any artifact or contract key is missing. Before Task 7 the files do not satisfy the contract, which is the intended red state.

- [ ] **Step 3: Fix contract gaps in the notebook builder and artifacts, not in the tests**

If a key or file is missing, update the builder/artifact writer and re-run Task 7. Do not weaken the assertions.

- [ ] **Step 4: Run the tests to verify they pass**

```powershell
uv run pytest tests/test_real_artifacts.py -v
```

Expected: 5 passed.

- [ ] **Step 5: Commit**

```powershell
git add tests/test_real_artifacts.py tests/test_artifacts.py tests/test_pipeline.py
git commit -m "test: pin the real model artifact contract and inference parity"
```

---

### Task 9: Streamlit entry point, theme, and Predict view

**Files:**
- Create: `main.py`, `.streamlit/config.toml`, `samolet/views/__init__.py`, `samolet/views/predict.py`
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: `samolet.artifacts.load_bundle`, `samolet.pipeline.SamoletPipeline`, `samolet.analytics`, `samolet.ui`, `samolet.schema`.
- Produces:
  - `render_predict_tab(bundle, pipeline, train_reference, district_summary) -> None`
  - `main.py` that loads the bundle and renders header + four tabs.
  - `.streamlit/config.toml` with the light/dark theme from spec §10.

- [ ] **Step 1: Write the failing AppTest**

`tests/test_app.py`:

```python
from streamlit.testing.v1 import AppTest


def _submit_default_prediction():
    at = AppTest.from_file("main.py", default_timeout=60)
    at.run()
    assert not at.exception
    submit = [button for button in at.button if button.key == "predict_submit"][0]
    submit.click().run()
    return at


def test_app_renders_all_tabs():
    at = AppTest.from_file("main.py", default_timeout=60)
    at.run()
    assert not at.exception
    labels = [tab.label for tab in at.tabs]
    assert labels == ["Predict", "Batch", "Insights", "About"]


def test_predict_form_returns_a_price():
    at = _submit_default_prediction()
    assert not at.exception
    metrics = {metric.label: metric.value for metric in at.metric}
    assert "Estimated price" in metrics
    assert "₽" in metrics["Estimated price"]
    assert "Price per m²" in metrics
```

- [ ] **Step 2: Run the test to verify it fails**

```powershell
uv run pytest tests/test_app.py::test_app_renders_all_tabs -v
```

Expected: FAIL because `main.py` does not exist.

- [ ] **Step 3: Implement the theme**

Write `.streamlit/config.toml` with the exact values from spec §10, including `[theme.light]` and `[theme.dark]`, the Space Grotesk/Inter/JetBrains Mono font URLs, `baseRadius = "10px"`, `buttonRadius = "10px"`, `showWidgetBorder = true`, `linkUnderline = false`, and the chart colour arrays.

- [ ] **Step 4: Implement `samolet/views/predict.py`**

The form uses `st.form("predict_form", border=True)` with two columns. Fields and keys:

- `predict_area` (`number_input`, min/max from `metadata["input_ranges"]["TotalArea"]`, default `input_defaults["TotalArea"]`)
- `predict_ceiling` (`number_input`, step 0.05)
- `predict_floor` (`number_input`, step 1)
- `predict_floors` (`number_input`, step 1)
- `predict_phase` (`number_input`, step 1)
- `predict_district` (`selectbox`, options `bundle.categorical_values["District"]`, index of `input_defaults["District"]`)
- `predict_class` (`segmented_control`, options `ORDINAL_CATEGORIES["Class"]`, default `input_defaults["Class"]`)
- `predict_property_type` (`selectbox`, options `bundle.categorical_values["PropertyType"]`)
- `predict_finishing` (`selectbox`, options `ORDINAL_CATEGORIES["Finishing"]`, default `input_defaults["Finishing"]`)
- `predict_submit` (`form_submit_button`, type primary, icon `:material/bolt:`)

On submit:

1. `errors = validate_apartment(area, ceiling, floor, floors_total)`; if errors, `st.error("\n".join(errors))` and return.
2. Build a one-row DataFrame with `MODEL_RAW_FEATURES`.
3. `model_input = pipeline.transform(raw)`; `prediction = float(bundle.model.predict(model_input)[0])`; `low, high = price_interval(...)`; `context = district_context(district, district_summary)`; `sens = sensitivity_table(...)`.
4. Store the result dict in `st.session_state["predict_result"]`.

Render the stored result: KPI row (`Estimated price`, `Price per m²`, `Likely range (80%)`), a caption with the district benchmark delta when available, `st.altair_chart(sensitivity_chart(sens), width="stretch")` inside a bordered container with the counterfactual caption, and an expander with the raw input and `model_input`.

Before the form, show the district caption: `f"{listings:,} listings · median {fmt_rub(median_price)} · {fmt_rub(median_price_per_sqm)}/m²"` or `"No benchmark for this district."`.

Two `st.pills` above the form ("Comfort 2-room", "Business 3-room") set the widget keys through `st.session_state` and clear `predict_result`.

- [ ] **Step 5: Implement `main.py` and `samolet/views/__init__.py`**

`main.py`:

```python
import streamlit as st
from samolet.artifacts import ArtifactError, load_bundle
from samolet.config import DISTRICT_SUMMARY_PATH, TRAIN_REFERENCE_PATH
from samolet.pipeline import SamoletPipeline
from samolet.views import render_about_tab, render_batch_tab, render_insights_tab, render_predict_tab
```

- `st.set_page_config(page_title="SAMOLET Price Intelligence", page_icon=":material/apartment:", layout="wide")`
- `@st.cache_resource def get_bundle()` calls `load_bundle()`; wrap in `try/except ArtifactError` and `st.error(...); st.stop()`.
- `@st.cache_data def get_csv(path: str)` reads the CSV.
- `@st.cache_resource def get_pipeline(bundle)` builds `SamoletPipeline`.
- Header: `st.title("SAMOLET apartment price intelligence")`, a one-sentence caption, and a horizontal container with badges for model type, test R², feature count, and district count.
- Tabs: `st.tabs(["Predict", "Batch", "Insights", "About"])` with icons via the `st.tabs` label syntax supported by the installed version. If icons are not supported on tab labels, omit them; keep the exact labels.
- Delegate to the four render functions.
- Footer caption: `"Trained on SAMOLET listings concentrated in the Moscow region. Estimates are model outputs, not appraisals."`

For this task, create placeholder `render_batch_tab`, `render_insights_tab`, and `render_about_tab` functions in their eventual files that render a single caption, so the app runs and the tab labels exist. Task 10 and 11 replace the placeholders.

- [ ] **Step 6: Run the tests to verify they pass**

```powershell
uv run pytest tests/test_app.py -v
```

Expected: 2 passed. If the form submit button is not present in `at.button`, inspect `at.get("button")` and use the keyed element; do not change the view's key.

- [ ] **Step 7: Commit**

```powershell
git add main.py .streamlit/config.toml samolet/views tests/test_app.py
git commit -m "feat: add streamlit shell, theme, and apartment prediction view"
```

---

### Task 10: Batch view

**Files:**
- Modify: `samolet/views/batch.py` (replace placeholder), `samolet/views/__init__.py` (if needed)
- Test: `tests/test_batch.py`

**Interfaces:**
- Consumes: `samolet.analytics.score_batch`, `unknown_value_report`, `samolet.config.BATCH_EXAMPLE_PATH`, `samolet.schema.MODEL_RAW_FEATURES`, `TARGET_COLUMN`.
- Produces: `render_batch_tab(bundle, pipeline, district_summary) -> None`.

- [ ] **Step 1: Write the failing tests**

`tests/test_batch.py`:

```python
import pandas as pd

from samolet.analytics import score_batch, unknown_value_report
from samolet.config import BATCH_EXAMPLE_PATH
from samolet.pipeline import SamoletPipeline
from samolet.schema import MODEL_RAW_FEATURES, TARGET_COLUMN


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
```

- [ ] **Step 2: Run the tests to verify they fail**

```powershell
uv run pytest tests/test_batch.py -v
```

Expected: FAIL because `samolet.views.batch` still has the placeholder and the tests import analytics functions that exist. If the tests pass on analytics, that is fine; the view replacement is the remaining deliverable. Add a render assertion:

```python
def test_batch_tab_renders():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("main.py", default_timeout=60)
    at.run()
    assert not at.exception
    assert any("Upload a CSV" in markdown.value for markdown in at.markdown)
```

- [ ] **Step 3: Implement `samolet/views/batch.py`**

- `st.segmented_control("Data source", ["Upload CSV", "Example data"], default="Upload CSV", key="batch_source")`.
- Upload branch: `st.file_uploader("Apartment CSV", type="csv")`; read with `pd.read_csv`, drop `Unnamed:` columns, and reset the index.
- Example branch: read `BATCH_EXAMPLE_PATH`.
- Validate `MODEL_RAW_FEATURES` presence before scoring; `st.error("Missing required columns: ...")` and return.
- `unknown_value_report` → `st.warning("Unrecognized values: ...")` with the column lists.
- `score_batch` in a `try/except`; `st.error(f"Could not score the batch: {exc}")`.
- Summary row: rows scored, median predicted price, total portfolio value, and MAPE when present.
- Results table with `st.dataframe`, `hide_index=True`, `NumberColumn` for `predicted_price` / `price_per_sqm` / `interval_low` / `interval_high`, and `ProgressColumn` for `error_pct` when present.
- `st.download_button("Download predictions as CSV", ...)`.
- Empty input / no rows: specific error message.

- [ ] **Step 4: Run the tests to verify they pass**

```powershell
uv run pytest tests/test_batch.py tests/test_app.py -v
```

Expected: all pass.

- [ ] **Step 5: Commit**

```powershell
git add samolet/views/batch.py tests/test_batch.py
git commit -m "feat: add batch scoring view with validation and download"
```

---

### Task 11: Insights and About views

**Files:**
- Modify: `samolet/views/insights.py`, `samolet/views/about.py` (replace placeholders)
- Test: `tests/test_insights.py`, `tests/test_app.py` (add render assertions)

**Interfaces:**
- Consumes: `samolet.analytics.error_by_price_band`, `evaluate_test_frame`, `district_benchmarks`; `samolet.ui` charts; `samolet.schema.get_feature_definitions`.
- Produces: `render_insights_tab(bundle, test_preprocessed, train_reference, district_summary) -> None`; `render_about_tab(bundle, train_reference) -> None`.

- [ ] **Step 1: Write the failing tests**

`tests/test_insights.py`:

```python
import pandas as pd

from samolet.analytics import error_by_price_band
from samolet.schema import TARGET_COLUMN


def test_error_bands_have_expected_columns():
    frame = pd.DataFrame({
        "TotalArea": [50.0] * 8,
        TARGET_COLUMN: [1_000_000 * i for i in range(1, 9)],
    })
    predictions = [1_100_000 * i for i in range(1, 9)]
    bands = error_by_price_band(frame, predictions, n_bands=2)
    assert {"price_band", "listings", "mae", "mape", "median_actual"} <= set(bands.columns)
    assert bands["listings"].sum() == 8
```

Add to `tests/test_app.py`:

```python
def test_insights_and_about_render():
    at = AppTest.from_file("main.py", default_timeout=60)
    at.run()
    assert not at.exception
    assert any("Test R²" in metric.label for metric in at.metric)
    assert any("Model card" in markdown.value for markdown in at.markdown)
```

- [ ] **Step 2: Run the tests to verify they fail**

```powershell
uv run pytest tests/test_insights.py tests/test_app.py::test_insights_and_about_render -v
```

Expected: FAIL because the placeholder views do not render the metrics or model card.

- [ ] **Step 3: Implement `samolet/views/insights.py`**

- Read metrics from `bundle.metadata["metrics"]["test"]`; KPI row: Test R², RMSE, MAE, MAPE.
- Predicted vs actual: `predictions = bundle.model.predict(test_preprocessed[bundle.feature_names])`; build a frame with `actual`, `predicted`, `residual`; render `price_vs_actual_chart` and `residual_chart` in bordered containers.
- Importance: `st.segmented_control("Importance method", ["Gini", "Permutation"], key="importance_method")`; convert the metadata list to a DataFrame with a `label` column via `display_feature`; render `importance_chart`.
- District benchmarks: `district_benchmarks(district_summary)`; chart plus an expander with the full table.
- Market overview: `distribution_chart(train_reference, "TotalCost")` (or `TotalArea` if target is not present), `class_mix_chart(train_reference)`, and a sampled area-vs-price scatter using Altair directly.
- Error by price band: `error_by_price_band(test_preprocessed, predictions)`; table + chart.
- Cache the prediction and metrics computation with `@st.cache_data` if it takes more than a trivial time; pass DataFrames by value.

- [ ] **Step 4: Implement `samolet/views/about.py`**

- Intro paragraph describing the SAMOLET problem and the app.
- "Model card" bordered container with algorithm, target, training rows, split, feature groups, artifact path, and metrics from metadata.
- "How a prediction is made" numbered markdown: validate → fill defaults → encode → scale → predict → interval.
- Data dictionary: `get_feature_definitions()` → DataFrame with `Feature`, `Description`, `Type`, `Used by model` (Yes for `MODEL_RAW_FEATURES`, `Target` for `TARGET_COLUMN`, No otherwise).
- Limitations list from spec §9.
- Author block with the existing name, email, GitHub, LinkedIn.
- Training data preview expander with `train_reference.head(10)`.

- [ ] **Step 5: Run the tests to verify they pass**

```powershell
uv run pytest tests/test_insights.py tests/test_app.py -v
```

Expected: all pass.

- [ ] **Step 6: Commit**

```powershell
git add samolet/views/insights.py samolet/views/about.py tests/test_insights.py tests/test_app.py
git commit -m "feat: add model insights and model card views"
```

---

### Task 12: Documentation, cleanup, and full verification

**Files:**
- Modify: `README.md`, `requirements.txt`, `pyproject.toml` (only if dependency metadata drifted)
- Delete: `models/scaling_stats.joblib`, `models/encodings.joblib` if present
- Test: full suite

**Interfaces:**
- Consumes: every prior task.
- Produces: a repository a new engineer can clone, install, run, and verify.

- [ ] **Step 1: Rewrite `README.md`**

Include: project overview, actual metrics from `models/model_metadata.joblib`, the new directory structure, notebook execution command, Streamlit run command, test command, artifact table, model pipeline summary, limitations, and author. Remove all Gradio, Hugging Face Spaces, and `src/` references. Do not copy the old 0.9786 metric unless metadata matches it.

- [ ] **Step 2: Delete stale artifacts**

```powershell
Remove-Item -Force models\scaling_stats.joblib -ErrorAction SilentlyContinue
Remove-Item -Force models\encodings.joblib -ErrorAction SilentlyContinue
git rm --cached models/scaling_stats.joblib models/encodings.joblib 2>$null
```

Expected: the model directory contains only the six joblib files plus `district_summary.csv`.

- [ ] **Step 3: Run the full test suite**

```powershell
uv run pytest -q
```

Expected: all tests pass, 0 failures.

- [ ] **Step 4: Smoke-test the running app**

```powershell
$uv = (Get-Command uv).Source
$proc = Start-Process -FilePath $uv -ArgumentList "run","streamlit","run","main.py","--server.headless","true","--server.port","8501" -PassThru
Start-Sleep -Seconds 8
(Invoke-WebRequest -UseBasicParsing http://localhost:8501/_stcore/health).Content
Stop-Process -Id $proc.Id
```

Expected: `ok`. Then stop the Streamlit process by PID. If the health check fails, read the process output before changing code.

- [ ] **Step 5: Verify no dead imports remain**

```powershell
rg -n "gradio|beautifulsoup4|dotenv|from src|import src" --glob "*.py" --glob "*.toml" --glob "*.txt" .
```

Expected: no matches outside `reference_revamp_v2/`.

- [ ] **Step 6: Commit and push**

```powershell
git add README.md requirements.txt pyproject.toml models
git commit -m "docs: document the streamlit app and refreshed model contract"
git push -u origin feat/app-revamp
```

Report the push result, including LFS upload status. Do not merge to `main`.

---

## Self-Review Notes

- **Spec coverage:** every spec section maps to a task: structure (§5) → Tasks 1–7; module contracts (§6) → Tasks 2–6; artifact contract (§7) → Tasks 3, 7, 8; notebook (§8) → Task 7; app behaviour (§9) → Tasks 9–11; visual design (§10) → Task 9; testing (§11) → Tasks 3–8, 10–12; dependencies (§12) → Tasks 1, 12; migration (§13) → all; risks (§14) → Review Focus and Task 12 smoke checks.
- **Type consistency:** `ModelBundle` fields are used consistently by `save_bundle`, `load_bundle`, `SamoletPipeline.from_bundle`, and the views. `feature_names` is always the ordered model matrix. `metadata["features"]["scaling_config"]` is the only scaling key the pipeline reads. `score_batch` returns `(scored, summary)` everywhere.
- **Review Focus tests:** each of the five failure modes has a named test in Task 3, 4, 5, 9, or 10.
- **Proportion:** the plan names interfaces, exact values, and test assertions; it does not transcribe function bodies except where the notebook's fixed decisions require them.
