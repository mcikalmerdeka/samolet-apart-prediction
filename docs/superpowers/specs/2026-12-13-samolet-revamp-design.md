# SAMOLET Revamp — Notebook, Artifact Contract, and Streamlit App

**Date:** 2026-12-13
**Status:** Approved design, ready for implementation planning
**Branch:** `feat/app-revamp`
**Reference:** `reference_revamp_v2/` (structure and engineering patterns only; not committed)

## 1. Context

The repository currently contains:

- `notebook.ipynb` — a 79-cell training notebook that imports from `src.core`, a stale copy of the data-science utilities.
- `main.py` — a Gradio interface that loads artifacts produced by the stale notebook and asks users for 20 inputs, 11 of which the final model does not use.
- `src/` — `src/core` duplicates the utility modules; `src/config` holds paths for the Gradio app.
- `utils/` — the current shared data-science package (preprocessing, feature selection, statistics, visualization, regression evaluation/tuning, and more). It is vendored and must not be edited.
- `models/` — artifacts produced by the old notebook and tracked with Git LFS.
- `reference_revamp_v2/` — an unrelated project that already uses `utils/` and a modular Streamlit app. It is the engineering reference for structure, not for visual design.

The old notebook and the old app share no code, so preprocessing is duplicated and can drift from what the model was trained on. The revamp fixes that by giving training and serving one pipeline module.

## 2. Goals

1. Rebuild `notebook.ipynb` so that every analysis and modelling step uses `utils/`, executes top-to-bottom from a clean kernel, and writes a fresh, complete artifact set into `models/`.
2. Replace the Gradio app with a Streamlit app that reads those artifacts through one shared pipeline, so a raw apartment row is transformed exactly as it was during training.
3. Remove dead code: `src/`, Gradio-only dependencies, redundant artifacts, and hardcoded categorical choices that no longer match the data.
4. Ship a UI that is designed for this product rather than copied from the reference, following the `developing-with-streamlit` skill.
5. Verify the result with automated tests and a real notebook execution, then commit at checkpoints on `feat/app-revamp`.

## 3. Non-goals

- No new modelling algorithm beyond the five baseline candidates already used (Linear Regression, KNN, Decision Tree, Random Forest, XGBoost).
- No new external data, scraping, or geocoding.
- No model-serving API, authentication, database, or multi-user persistence.
- No changes to `utils/`.
- No attempt to preserve the old 0.9786 R² claim; the notebook reports the metrics it actually produces.

## 4. Users and success criteria

**Primary user:** a SAMOLET analyst or sales manager who needs a price estimate for a listing and an explanation of what drives it.

**Success criteria:**

- `jupyter nbconvert --execute notebook.ipynb` completes with no errors and writes every artifact listed in §7.
- Reloading the artifacts and scoring a raw test row produces the same prediction (within `1e-6`) as scoring the notebook's preprocessed test row.
- `streamlit run main.py` renders all four tabs; submitting the predict form returns a price; the example batch scores and downloads.
- `pytest` passes from a clean environment with the repository's dev dependencies.
- No import of `src`, `gradio`, `beautifulsoup4`, or `python-dotenv` remains in tracked Python code.

## 5. Architecture

```
utils/                       # vendored data-science package — read-only
samolet/                     # project package
  __init__.py
  config.py                  # filesystem paths
  schema.py                  # feature groups, ordinal orders, display names, data dictionary
  artifacts.py               # ModelBundle dataclass + load/save
  pipeline.py                # raw rows -> model matrix; shared with the notebook
  analytics.py               # metric normalisation, intervals, sensitivity, benchmarks
  ui.py                      # formatting + Altair chart builders
  views/
    __init__.py
    predict.py
    batch.py
    insights.py
    about.py
main.py                      # Streamlit entry point
notebook.ipynb               # rebuilt training notebook
.streamlit/config.toml       # light + dark theme
tests/
  conftest.py
  test_artifacts.py
  test_pipeline.py
  test_analytics.py
  test_app.py
```

**Dependency direction:** `schema` and `config` have no dependencies on the app. `pipeline` depends on `utils`, `schema`, and `artifacts`. `analytics` depends on `schema`. `ui` depends on `altair`. Views depend on all of the above. `main.py` depends only on `views`, `artifacts`, and `config`. The notebook imports `schema`, `pipeline`, `analytics`, and `utils`; it never imports `streamlit`.

`src/` is deleted. `reference_revamp_v2/` is added to `.gitignore`.

## 6. Module contracts

### 6.1 `samolet/config.py`

Single source of filesystem paths, derived from `Path(__file__).resolve().parents[1]`:

- `PROJECT_ROOT`, `DATA_DIR`, `MODELS_DIR`, `OUTPUT_DIR`
- `CASE_DATA_PATH`, `TRAIN_REFERENCE_PATH`, `BATCH_EXAMPLE_PATH`
- `TEST_RAW_PATH`, `TEST_PREPROCESSED_PATH`
- `MODEL_PATH`, `FEATURE_NAMES_PATH`, `FEATURE_ENCODERS_PATH`, `SCALERS_PATH`, `CATEGORICAL_VALUES_PATH`, `MODEL_METADATA_PATH`, `DISTRICT_SUMMARY_PATH`

No logging configuration module. The app and notebook use the standard library logger only where a message is useful.

### 6.2 `samolet/schema.py`

Constants and metadata, no side effects:

- `TARGET_COLUMN = "TotalCost"`
- `NUMERIC_COLUMNS` (9 raw numeric fields)
- `CATEGORICAL_COLUMNS` (10 raw categorical fields)
- `ORDINAL_COLUMNS = ["Class", "Finishing"]`
- `ORDINAL_CATEGORIES` (ordered Russian labels exactly as in the data)
- `NOMINAL_COLUMNS` (8 one-hot candidates)
- `MEAN_ENCODING_COLUMNS = ["District"]`
- `MODEL_RAW_FEATURES` — the 9 raw fields the final model consumes: `TotalArea`, `FloorsTotal`, `Phase`, `Floor`, `CeilingHeight`, `Class`, `Finishing`, `District`, `PropertyType`
- `OPTIONAL_RAW_FEATURES` — the remaining raw fields the encoders require; filled with training defaults at inference
- `SCALING_CONFIG` — `minmax` for `Class`, `Phase`, `Finishing`; `standard` for `TotalArea`, `CeilingHeight`, `FloorsTotal`, `District`
- `BASE_SELECTED_FEATURES` — the seven base columns plus the `PropertyType_*` prefix rule
- `FEATURE_LABELS` — human-readable labels for charts and tables
- `get_feature_definitions()` — data dictionary used by the About tab
- `display_feature(name)` — strips the `PropertyType_` prefix for chart labels

Values are validated at import time only where a typo would silently break training (e.g. every ordinal column has an order list).

### 6.3 `samolet/artifacts.py`

```python
@dataclass(frozen=True)
class ModelBundle:
    model: Any
    feature_names: list[str]
    encoders: dict[str, Any]
    scalers: dict[str, Any]
    categorical_values: dict[str, list[Any]]
    metadata: dict[str, Any]

def load_bundle(models_dir: Path = MODELS_DIR) -> ModelBundle
def save_bundle(bundle: ModelBundle, models_dir: Path = MODELS_DIR) -> None
```

- `load_bundle` raises a single `ArtifactError` with the missing file names when the directory is incomplete. It does not swallow `joblib` errors.
- `save_bundle` writes the six `joblib` model files only (model, feature names, encoders, scalers, categorical values, metadata). The notebook writes the three CSV deliverables (`district_summary.csv`, `train_reference.csv`, `batch_example.csv`) with explicit `to_csv` cells.
- The app never writes model artifacts. `district_summary.csv` is loaded with `pd.read_csv` outside the bundle.
- `metadata["schema_version"]` is `1`. `load_bundle` rejects an unknown major version with a clear message.

### 6.4 `samolet/pipeline.py`

```python
class SamoletPipeline:
    def __init__(self, encoders, scalers, feature_names, metadata): ...
    @classmethod
    def from_bundle(cls, bundle: ModelBundle) -> "SamoletPipeline": ...
    def prepare_input(self, raw: pd.DataFrame) -> pd.DataFrame
    def transform(self, raw: pd.DataFrame) -> pd.DataFrame

def apply_outlier_bounds(data: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame
def build_input_defaults(train_reference: pd.DataFrame) -> dict[str, Any]
```

`prepare_input`:

1. Validates that `MODEL_RAW_FEATURES` are present; raises `ValueError` listing missing columns.
2. Coerces numeric fields with `pd.to_numeric(errors="coerce")`, then fills missing numerics with training medians from metadata.
3. Normalises categorical strings (strip), replaces missing/unknown values with the training mode for ordinal columns so encoding cannot yield NaN, and leaves one-hot/mean-encoded unknowns to the encoders' documented behaviour.
4. Adds every `OPTIONAL_RAW_FEATURES` column with its training default when absent.

`transform`:

1. `prepare_input`
2. `utils.feature_encoding(..., encoders=self.encoders, handle_unknown="ignore")`
3. reindex to `self.feature_names`, filling absent one-hot columns with `0`
4. `utils.feature_scaling(..., scaling_config=metadata["scaling_config"], scaler=self.scalers)`
5. return a float frame with columns in `feature_names` order

`apply_outlier_bounds` takes the summary returned by `filter_outliers(..., detect_only=True)` and keeps rows inside the training lower/upper limits. It is the only place that logic lives. The current notebook uses the IQR summary as a diagnostic and does not filter legitimate luxury tails; the helper remains for callers that need consistent bounds.

### 6.5 `samolet/analytics.py`

Pure functions, no Streamlit:

- `flatten_metrics(eval_result: dict) -> dict[str, float]` — turns `eval_regression`'s nested output into `r2`, `rmse`, `mae`, `mape`, `mse` plus selected CV means.
- `price_intervals(model, model_input, lower=10, upper=90) -> tuple[np.ndarray, np.ndarray]` — percentiles of the per-tree predictions for a whole batch in one pass.
- `price_interval(model, model_input, lower=10, upper=90) -> tuple[float, float]` — the single-row convenience wrapper.
- `price_per_sqm(price, area) -> float`.
- `district_context(district, district_summary) -> dict | None` — median price/m², listings, median area, dominant class.
- `sensitivity_table(model, pipeline, raw_row, defaults, top_n=6) -> pd.DataFrame` — for each used raw feature, replace it with its training default, transform, predict, and report `delta = baseline - counterfactual`. Labelled as sensitivity, never as additive attribution.
- `evaluate_test_frame(model, test_preprocessed) -> dict` — metrics on the saved test set using its true `TotalCost`.
- `error_by_price_band(test_preprocessed, predictions, n_bands=4) -> pd.DataFrame`.
- `district_benchmarks(district_summary, top_n=15, metric="median_price_per_sqm") -> pd.DataFrame`.
- `unknown_value_report(raw, categorical_values) -> dict[str, list]` — unknown categories per column for batch warnings.

### 6.6 `samolet/ui.py`

Formatting helpers and Altair builders. Charts use the theme's categorical colours, readable axis titles, tooltips, and no chartjunk.

- `fmt_rub(value)`, `fmt_rub_compact(value)` (`₽ 12.4M`), `fmt_percent`, `fmt_sqm`
- `price_vs_actual_chart(frame)`
- `residual_chart(frame)`
- `importance_chart(table, value_col, label_col)`
- `sensitivity_chart(table)`
- `district_benchmark_chart(table)`
- `distribution_chart(frame, column, bin_count=30)`
- `error_band_chart(table)`
- `class_mix_chart(frame)`

### 6.7 `main.py`

1. `st.set_page_config(page_title="SAMOLET Price Intelligence", page_icon=":material/apartment:", layout="wide")`
2. Load the bundle with `@st.cache_resource`; on `ArtifactError`, show the error and `st.stop()`.
3. Header: title, one-sentence description, badge row (model, test R², feature count, district count).
4. Four tabs with icons: Predict, Batch, Insights, About.
5. Footer caption with the training-data caveat.

No `if __name__ == "__main__"` guard.

## 7. Artifact contract

Written by the notebook, read by the app. All `joblib` files are Git LFS-tracked.

| File | Content | Consumer |
|---|---|---|
| `models/rf_tuned_model.joblib` | Fitted `RandomForestRegressor` (bare estimator) | predict, batch, insights |
| `models/feature_names.joblib` | Ordered list of selected model columns | pipeline, insights |
| `models/feature_encoders.joblib` | Output of `feature_encoding` on train | pipeline |
| `models/scalers.joblib` | Dict of fitted scalers by method | pipeline |
| `models/categorical_values.joblib` | Valid raw category values from train | forms, batch validation |
| `models/model_metadata.joblib` | See below | app, About, Insights |
| `models/district_summary.csv` | District benchmarks | predict context, insights |
| `data/train_reference.csv` | 5,000-row cleaned training sample | defaults, ranges, histograms |
| `data/batch_example.csv` | 20 realistic raw rows | batch example |
| `data/test_data_5%_raw.csv` | Untouched test rows | batch examples, parity check |
| `data/test_data_5%_preprocessed.csv` | Scaled test matrix + target | test metrics, parity check |

`models/scaling_stats.joblib` and `models/encodings.joblib` are no longer written; the existing files are deleted from the branch.

`model_metadata.joblib` is a plain dict:

```python
{
  "schema_version": 1,
  "trained_at": "<ISO-8601 UTC>",
  "python_version": "<sys.version.split()[0]>",
  "sklearn_version": "<sklearn.__version__>",
  "model_type": "RandomForestRegressor",
  "target": "TotalCost",
  "target_unit": "RUB",
  "best_params": {...},                 # keys without the "rf__" pipeline prefix
  "best_cv_score": float,
  "search": {"method": "random", "n_iter": int, "n_splits": int,
             "n_repeats": int, "scoring": "r2", "fit_seconds": float},
  "split": {"train": int, "validation": int, "test": int,
            "test_fraction": 0.05, "random_state": 42},
  "features": {
      "selected": [...],
      "raw_used": [...],
      "ordinal_columns": [...],
      "nominal_columns": [...],
      "mean_encoding_columns": [...],
      "ordinal_categories": {...},
      "scaling_config": {...}
  },
  "metrics": {"validation": {...}, "test": {...}},   # flatten_metrics output
  "importance": {"gini": [...], "permutation": [...]},
  "input_defaults": {column: value},     # medians / modes from train
  "input_ranges": {column: {"min": float, "max": float}},
  "district_count": int,
  "train_rows": int
}
```

The app reads numbers only from this metadata; no metric is hardcoded in views.

## 8. Notebook rebuild

The builder uses `nbformat` in the temp directory. The notebook is the committed deliverable. After execution, markdown cells that quote results are updated in place from the real output values.

### Stage 0 — Header

Title, SAMOLET context, dataset description (59,310 listings, 113 districts, Moscow region), notes on `utils/`, leakage discipline, and the artifacts produced. Problem statement, goals (primary: accurate price estimate; secondary: explain drivers), objectives, and business metrics (MAPE as the headline, R², median absolute error in RUB).

### Stage 1 — EDA

1. Imports and settings; `np.random.seed(42)`.
2. Load `data/case_data.csv`; sample rows; shape.
3. `check_data_information` + displayed table.
4. Feature dictionary markdown table.
5. Column decisions: drop columns with ≥90% missing (`HouseNumber`, `Plot`, `InstallmentUntil`, `InstallmentMonths`, `PIBNumber`, `LayoutType`, `Axis`, `PlotArea`) and constant `Status`; keep the 19 modelling fields plus `District` and target.
6. Univariate numeric: `plot_dynamic_hisplots_kdeplots`, `describe_numerical_combined`, `identify_distribution_types`.
7. Univariate categorical: `plot_dynamic_countplot`, `describe_categorical_combined`.
8. Bivariate: Spearman + Kendall heatmaps; `TotalArea` vs `TotalCost` regplot with R²; price by `Class` and `Finishing` boxplots; district price/m² ranking.
9. Geography: `District`/`Address` cardinality, frequency distribution; rationale for keeping `District` and mean-encoding it.
10. EDA findings markdown with real numbers.

### Stage 2 — Basic cleaning

11. Audit counts for impossible values: `Floor < 0`, `TotalCost <= 0`, `CeilingHeight <= 0`, duplicate rows.
12. Remove those rows with a printed before/after shape. This happens before splitting because it is a data-quality rule, not a statistic learned from data.

### Stage 3 — Split

13. Leakage rationale and 75/20/5 strategy, stratified by `Class`.
14. Split, print sizes, save raw test immediately.

### Stage 4 — Preprocessing (train and validation only)

15. IQR audit on train with `filter_outliers(columns=NUMERIC_COLUMNS, detect_only=True, threshold=1.5)` and boxplots. Record how many rows a 1.5x filter would remove.
16. Do not remove rows: the removed tail is mostly legitimate large and luxury apartments, and the test set keeps them. Keep the basic cleaning only; print training, validation, and test sizes.
17. Encoding rationale: ordinal (`Class`, `Finishing`), one-hot (8 nominal columns, `drop_first=True`), mean encoding (`District`, `TargetEncoder` with `cv=5`, `smooth="auto"`, `target_type="continuous"`). Fit on train, transform validation and test.
18. Feature diagnostics: `calculate_correlation_tabular`, `calculate_vif`, `calculate_feature_importance` with `f_regression` and `mutual_info`.
19. Feature selection: base features plus `PropertyType_*` dummies that cover at least 1% of training rows; rarer dummies add noise. Validate with a 3-fold `LinearRegression` R² comparison against the full encoded matrix; record both scores and print the final list.
20. Scaling rationale; before/after distribution plots; `feature_scaling` fit on train, transform validation and test.
21. Save preprocessed test.

### Stage 5 — Modelling and evaluation

22. Train Linear Regression, KNN, Decision Tree, Random Forest, XGBoost on the training set.
23. Evaluate each on validation with `eval_regression` (`plot_predicted_vs_actual=True`, residual plots off for baselines, `display=False` to keep output clean).
24. `compare_cv_metrics` comparison table.
25. Model-selection markdown based on the actual table.
26. Tune Random Forest with `tune_pipelines` using the shared `get_hyperparameters("randomforest", search_method="random")` grid, with `rf__criterion` corrected to `["squared_error", "absolute_error"]` because the vendored random grid contains `friedman_mse`, which scikit-learn 1.10 rejects for `RandomForestRegressor`. Use `n_iter` chosen by the timing rule above, `n_splits=3`, `n_repeats=1`, `scoring="r2"`. The notebook includes one timing benchmark of a single RF fit before choosing `n_iter`, with the rule: keep the tuning step under 15 minutes on the target machine. Do not edit `utils/`.
27. Extract `best_params_`, strip the `rf__` prefix, retrain a clean `RandomForestRegressor` on the full training set, evaluate on validation.
28. Interpretability: Gini importance table and bar chart; permutation importance on validation (`n_repeats=10`, `scoring="r2"`); top-15 comparison; correlation matrix of the top 10; save both PNGs to `output/`.
29. Interpretability findings markdown with real rankings.

### Stage 6 — Final test evaluation

30. `eval_regression` on the untouched test set with full plots; flattened metrics table.
31. Final summary markdown comparing train/validation/test and stating the error in RUB and percent.

### Stage 7 — Artifacts

32. Save the model, feature names, encoders, scalers, categorical values, metadata, district summary, train reference sample, and batch example.
33. Print the artifact table with sizes.
34. Reload the bundle through `load_bundle` + `SamoletPipeline`, score one raw test row, and assert parity with the preprocessed row and the model's direct prediction. Print the comparison.
35. Final markdown: how to run the notebook, the app, and the tests.

## 9. Streamlit app behaviour

### Predict

- Intro sentence and two example `st.pills` (comfort 2-room, business 3-room).
- Form, two columns:
  - **Layout:** total area, ceiling height, floor, floors total, phase.
  - **Property:** district (`selectbox`, 113 options), class (`segmented_control`), property type (`selectbox`), finishing (`selectbox`).
- District caption updates with listings and median price/m² from `district_summary.csv`.
- On submit: `pipeline.transform` then `model.predict`, `price_interval`, `price_per_sqm`, `district_context`, `sensitivity_table`.
- Result block:
  - KPI row: estimated price, price per m², 80% likely range.
  - Comparison line: delta vs district median price/m².
  - Sensitivity bar chart with a caption explaining the counterfactual method.
  - Expander with the raw input and the 7–23 model columns actually used.
- Errors show the real exception message in `st.error`; no blank page.
- Result persists in `st.session_state` until the form is submitted again.

### Batch

- Source `segmented_control`: Upload CSV / Example data.
- Required columns are `MODEL_RAW_FEATURES`; optional columns are accepted and ignored; `TotalCost` is optional.
- Unknown categories and imputed values are reported in a caption, not silently fixed.
- Score in one pass with `pipeline.transform`, then show: rows scored, median predicted price, total portfolio value, and MAPE when `TotalCost` exists.
- Results table: row, district, class, area, predicted price, price/m², interval width; `NumberColumn` for prices, `ProgressColumn` for price/m² percentile.
- Download results as CSV.
- Empty/invalid uploads produce a specific error message.

### Insights

- KPI row from `model_metadata["metrics"]["test"]`: R², RMSE, MAE, MAPE.
- Predicted vs actual scatter with a 45° reference line and residual histogram.
- Importance `segmented_control`: Gini / Permutation → bar chart, top 15.
- District benchmark chart (median price/m², top 15) with an expander table for all 113.
- Market overview: price distribution, area-vs-price scatter (sample of `train_reference.csv`), class mix.
- Error by price band table/chart from the saved test set.
- All heavy computations cached with `@st.cache_data`.

### About

- Project story and SAMOLET context.
- Model card with algorithm, target, training rows, feature groups, artifact path, evaluation split, and metrics read from metadata.
- "How a prediction is made" numbered pipeline.
- Data dictionary from `get_feature_definitions()` with a "used by model" column.
- Limitations: Moscow-region training data, no temporal features, the IQR audit is diagnostic; legitimate luxury prices stay but the elite segment is sparse, model correlation is not causation, LFS artifact size.
- Author and links.

## 10. Visual design

Theme in `.streamlit/config.toml`; no custom CSS or HTML.

- **Light:** primary `#1F3A5F` (blueprint blue), background `#FBF9F4` (warm paper), secondary `#F1ECE1`, text `#1B1B18`, links `#B45309`, border `#E2DACB`.
- **Dark:** primary `#2563EB`, background `#0E1620`, secondary `#17212C`, text `#F4F0E8`, links `#F59E0B`, border `#2B3A4A`.
- **Charts:** categorical palette anchored on burnt orange `#C2410C`, blueprint blue `#1F3A5F`, brass `#B08D57`, teal `#0F766E`; dark-mode variants lighten each hue.
- **Type:** Space Grotesk headings, Inter body, JetBrains Mono code/numerals; base 15px; heading scale `[38, 28, 22, 18, 16, 14]`.
- **Shape:** 10px base and button radius, widget borders shown, link underlines off.
- **Layout rules:** horizontal containers for KPI/button rows, at most 4 columns, bordered cards for grouped content, no dividers, sentence-case labels, Material icons over emojis.

## 11. Testing and verification

### Automated (`pytest`)

- `test_artifacts.py`: every contract file exists; metadata keys and schema version; selected features equal `feature_names`; metrics are finite; district summary covers the metadata's district count.
- `test_pipeline.py`: raw test row and preprocessed test row produce identical model predictions; `prepare_input` fills optional columns; unknown district/class values still yield a finite prediction; missing required column raises a message naming it.
- `test_analytics.py`: `flatten_metrics` on a synthetic `eval_regression` dict; interval ordering; sensitivity deltas are finite; error bands cover all rows.
- `test_app.py` (`streamlit.testing.v1.AppTest`): app renders; predict form is submitted and shows a price; example batch is scored and the download button exists; Insights and About render without exceptions.

### Manual / observed

- `streamlit run main.py` on port 8501: submit one prediction, score the example batch, switch theme.
- Notebook executed headlessly; outputs inspected for errors and real plots.
- Artifact reload check in the notebook's final cell.

### Fresh-environment check

`uv sync --group dev` then `uv run pytest` after removing `__pycache__`. Every imported local package (`utils`, `samolet`) is tracked.

## 12. Dependencies and configuration

- Add runtime: `streamlit`, `category-encoders`, `joblib`.
- Remove runtime: `beautifulsoup4`, `python-dotenv`.
- Add dev group: `pytest`, `nbconvert`, `nbclient`, `nbformat`.
- Keep `requirements.txt` aligned with runtime dependencies.
- Add `.gitignore` entries: `reference_revamp_v2/`, `.pytest_cache/`.
- Update `README.md`: new structure, notebook instructions, Streamlit run command, metrics from metadata, artifact list, limitations.
- Delete `src/README.md` together with the `src/` directory.

## 13. Migration order

1. Add dependencies; delete `src/`; add `.gitignore` entries.
2. Add `samolet/` schema, config, artifacts, pipeline, analytics, ui modules.
3. Build and execute the notebook; inspect metrics; update result markdown.
4. Verify artifact reload and pipeline parity.
5. Build the Streamlit views and entry point; add theme.
6. Add tests; run `pytest`.
7. Run the app; smoke-test all tabs.
8. Update README and requirements; remove stale artifacts.
9. Commit checkpoints.

## 14. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Random Forest tuning exceeds the notebook time budget | Benchmark one fit; cap the tuning step at 15 minutes; random search with 3-fold CV. |
| Git LFS quota or push failure for the 485 MB model | Commit the pointer; push with LFS enabled; report the exact push error if credentials fail. |
| New cleaning changes model quality | Report actual metrics; do not tune to match the old number. |
| Streamlit version lacks `st.badge`/`st.segmented_control`/`st.container(horizontal=True)` | Install the current Streamlit; check APIs before writing views; fall back to supported equivalents only if an API is missing. |
| Unknown categories in batch break encoding | `prepare_input` normalises ordinals; unknown one-hot/mean categories use documented encoder fallbacks; batch warns. |
| App and notebook drift | One `SamoletPipeline`; parity test against the saved preprocessed test set. |

## 15. Acceptance criteria

- [ ] `notebook.ipynb` executes end-to-end from a clean kernel.
- [ ] `models/` and `data/` contain every contract file in §7; stale artifacts removed.
- [ ] Notebook final cell proves raw-row and preprocessed-row parity.
- [ ] `main.py` runs the four-tab Streamlit app.
- [ ] Predict, batch, download, insights, and about all work.
- [ ] `pytest` passes.
- [ ] No `src`, `gradio`, `beautifulsoup4`, or `python-dotenv` references remain.
- [ ] README and dependency files describe the new system.
- [ ] Changes committed on `feat/app-revamp`.
