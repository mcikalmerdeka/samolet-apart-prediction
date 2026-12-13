# SAMOLET Apartment Price Intelligence

A machine learning system that estimates apartment prices for **SAMOLET Group** (ПАО «ГК «Самолет»), one of Russia's largest residential developers. The repository contains a reproducible training notebook, a shared preprocessing contract, and a four-tab Streamlit application.

## What the app does

- **Predict** — estimates one apartment from the eight fields that actually move the price, with price per m², an 80% ensemble interval, and a district benchmark.
- **Batch** — scores an uploaded CSV, reports MAPE when actual prices are present, and downloads the results.
- **Insights** — shows held-out metrics, predicted-vs-actual and residual plots, Gini and permutation importance, district price benchmarks, and error by price band.
- **About** — a model card, data dictionary, prediction pipeline, and limitations.

## Model performance

| Metric | Value |
|---|---|
| Test R² | 0.9634 |
| Test RMSE | ₽ 14,681,233 |
| Test MAE | ₽ 3,214,944 |
| Test MAPE | 7.97% |
| Validation R² | 0.8552 |
| Training rows used | 44,438 |
| Test rows | 2,963 |

These values are read from `models/model_metadata.joblib`; the notebook and app never hardcode them. Validation R² is lower because a few very expensive listings dominate squared error there; validation and test MAPE agree at about 8%.

## Project structure

```
├── samolet/                  # Project package
│   ├── config.py             # Filesystem paths
│   ├── schema.py             # Feature groups, category order, data dictionary
│   ├── artifacts.py          # Versioned model bundle
│   ├── pipeline.py           # Raw row -> model matrix (shared with the notebook)
│   ├── analytics.py          # Metrics, intervals, sensitivity, district benchmarks
│   ├── ui.py                 # Formatting and Altair charts
│   └── views/                # Predict, Batch, Insights, About
├── utils/                    # Vendored data-science utilities (read-only)
├── models/                   # Model artifacts (Git LFS)
├── data/                     # Source data, test split, reference sample, batch example
├── output/                   # Importance plots
├── tests/                    # Unit, contract, parity, and AppTest coverage
├── notebook.ipynb            # EDA, preprocessing, training, evaluation, artifact export
├── main.py                   # Streamlit entry point
├── .streamlit/config.toml    # Light and dark theme
├── pyproject.toml            # Dependencies and pytest config
└── requirements.txt          # Pip-compatible runtime dependencies
```

## Quick start

```powershell
# Install runtime and development dependencies
uv sync --group dev

# Re-run the training notebook (writes models/, data/, output/)
uv run jupyter nbconvert --to notebook --execute --inplace notebook.ipynb --ExecutePreprocessor.timeout=3600

# Run the app
uv run streamlit run main.py

# Run the tests
uv run pytest
```

The notebook needs `data/case_data.csv`. The app needs the artifacts in `models/` and the CSV deliverables in `data/`; the notebook produces all of them.

## How the model works

1. **Split before preprocessing** — 75% train, 20% validation, 5% test, stratified by property class.
2. **Outliers** — IQR is an audit only. Basic cleaning removes impossible values; legitimate large and luxury apartments stay in training because the test split keeps them.
3. **Encoding** — ordinal for `Class` and `Finishing`, one-hot for low-cardinality nominal fields, smoothed cross-fitted target encoding for `District`.
4. **Feature selection** — the seven base drivers plus the `PropertyType` dummies that cover at least 1% of training rows; the notebook records the Linear Regression comparison against the full encoded matrix.
5. **Scaling** — min-max for bounded ordinal codes, standard scaling for area, ceiling height, floors, and the target-encoded district.
6. **Model** — a tuned Random Forest Regressor; the 10th–90th percentiles of its trees provide the app's likely range.
7. **Serving** — `samolet.pipeline.SamoletPipeline` applies the saved encoders and scalers to a raw row, and a parity test proves raw-row and preprocessed-row predictions match.

## Artifacts

| File | Content |
|---|---|
| `models/rf_tuned_model.joblib` | Fitted Random Forest |
| `models/feature_names.joblib` | Ordered selected features |
| `models/feature_encoders.joblib` | Fitted ordinal, one-hot, and target encoders |
| `models/scalers.joblib` | Fitted min-max and standard scalers |
| `models/categorical_values.joblib` | Valid raw category values from training |
| `models/model_metadata.joblib` | Metrics, parameters, feature contract, defaults, importance tables |
| `models/district_summary.csv` | District price and listing benchmarks |
| `data/train_reference.csv` | 5,000-row cleaned training sample for defaults and charts |
| `data/batch_example.csv` | 20-row example batch |
| `data/test_data_5%_raw.csv` | Untouched test rows |
| `data/test_data_5%_preprocessed.csv` | Scaled test matrix with the target |

## Limitations

- The model is trained on SAMOLET listings concentrated in the Moscow region and should not be used unchanged elsewhere.
- There are no temporal features, so post-training market movements are not reflected.
- The IQR audit is diagnostic; legitimate luxury prices stay, but the elite segment is sparse and the largest misses are concentrated there.
- Predictions reflect correlation, not causation, and are not formal appraisals.
- The model artifact is a scikit-learn pickle; retrain it when dependency versions change materially.

## Author

Developed by **Muhammad Cikal Merdeka** · Data Analyst / Data Scientist

[Email](mailto:mcikalmerdeka@gmail.com) · [GitHub](https://github.com/mcikalmerdeka) · [LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)
