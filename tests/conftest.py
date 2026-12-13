import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from samolet.artifacts import ModelBundle
from samolet.pipeline import SamoletPipeline, build_input_defaults
from samolet.schema import (
    BASE_SELECTED_FEATURES,
    CATEGORICAL_COLUMNS,
    MEAN_ENCODING_COLUMNS,
    MODEL_RAW_FEATURES,
    NOMINAL_COLUMNS,
    NUMERIC_COLUMNS,
    ORDINAL_CATEGORIES,
    ORDINAL_COLUMNS,
    PROPERTY_TYPE_PREFIX,
    SCALING_CONFIG,
    TARGET_COLUMN,
)
from utils import feature_encoding, feature_scaling


@pytest.fixture(scope="session")
def raw_frame() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 80
    frame = pd.DataFrame(
        {
            "District": rng.choice(["A", "B", "C"], n),
            "Class": rng.choice(ORDINAL_CATEGORIES["Class"], n),
            "BuildingType": rng.choice(["Монолит", "Панель"], n),
            "PropertyType": rng.choice(["2 ккв", "3 ккв", "Студия"], n),
            "PropertyCategory": rng.choice(["Многокв. дом", "Апартаменты"], n),
            "Apartments": rng.choice(["Нет", "Да"], n),
            "Finishing": rng.choice(ORDINAL_CATEGORIES["Finishing"], n),
            "ApartmentOption": rng.choice(["Новостройка", "Переуступка"], n),
            "Mortgage": rng.choice(["Да", "Нет"], n),
            "Subsidies": rng.choice(["Нет", "Да"], n),
            "Layout": rng.choice(["Да", "Нет"], n),
            "FloorsTotal": rng.integers(5, 30, n),
            "Phase": rng.integers(1, 6, n),
            "Floor": rng.integers(1, 20, n),
            "CeilingHeight": rng.uniform(2.5, 3.2, n),
            "TotalArea": rng.uniform(25, 120, n),
            "AreaWithoutBalcony": rng.uniform(20, 110, n),
            "LivingArea": rng.uniform(10, 70, n),
            "KitchenArea": rng.uniform(5, 20, n),
            "HallwayArea": rng.uniform(2, 12, n),
        }
    )
    frame["TotalCost"] = (
        frame["TotalArea"] * 350_000
        + frame["Floor"] * 100_000
        + frame["District"].map({"A": 0, "B": 2_000_000, "C": 4_000_000})
    )
    return frame


@pytest.fixture(scope="session")
def fitted_artifacts(raw_frame: pd.DataFrame) -> ModelBundle:
    target = raw_frame[TARGET_COLUMN]
    features = raw_frame.drop(columns=[TARGET_COLUMN])

    encoded, encoders = feature_encoding(
        features,
        ordinal_columns=ORDINAL_COLUMNS,
        nominal_columns=NOMINAL_COLUMNS,
        mean_encoding_columns=MEAN_ENCODING_COLUMNS,
        ordinal_categories=ORDINAL_CATEGORIES,
        target=target,
        mean_target_type="continuous",
        mean_smooth="auto",
        mean_cv=5,
        handle_unknown="ignore",
    )
    feature_names = BASE_SELECTED_FEATURES + [
        col for col in encoded.columns if col.startswith(PROPERTY_TYPE_PREFIX)
    ]
    scaled, scalers = feature_scaling(
        encoded[feature_names], scaling_config=SCALING_CONFIG
    )
    model = RandomForestRegressor(n_estimators=10, random_state=42).fit(scaled, target)

    metadata = {
        "schema_version": 1,
        "features": {
            "selected": feature_names,
            "raw_used": MODEL_RAW_FEATURES,
            "ordinal_columns": ORDINAL_COLUMNS,
            "nominal_columns": NOMINAL_COLUMNS,
            "mean_encoding_columns": MEAN_ENCODING_COLUMNS,
            "ordinal_categories": ORDINAL_CATEGORIES,
            "scaling_config": SCALING_CONFIG,
        },
        "input_defaults": build_input_defaults(raw_frame),
        "input_ranges": {
            col: {
                "min": float(raw_frame[col].min()),
                "max": float(raw_frame[col].max()),
            }
            for col in NUMERIC_COLUMNS
        },
        "metrics": {"test": {"r2": 0.9}},
        "district_count": int(raw_frame["District"].nunique()),
    }
    categorical_values = {
        col: sorted(raw_frame[col].dropna().unique().tolist())
        for col in CATEGORICAL_COLUMNS + ["District"]
    }

    return ModelBundle(
        model=model,
        feature_names=feature_names,
        encoders=encoders,
        scalers=scalers,
        categorical_values=categorical_values,
        metadata=metadata,
    )


@pytest.fixture(scope="session")
def bundle(fitted_artifacts: ModelBundle) -> ModelBundle:
    return fitted_artifacts


@pytest.fixture(scope="session")
def pipeline(bundle: ModelBundle) -> SamoletPipeline:
    return SamoletPipeline.from_bundle(bundle)


from samolet.artifacts import load_bundle


@pytest.fixture(scope="session")
def real_bundle():
    return load_bundle()
