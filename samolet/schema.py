"""Dataset schema for the SAMOLET apartment price model.

This module is the single source of truth for raw feature groups, category
order, scaling choices, and the fields the deployed model actually consumes.
It has no I/O and no Streamlit dependency, so the notebook, pipeline, and app
can all import it.
"""

from __future__ import annotations

TARGET_COLUMN = "TotalCost"
TARGET_UNIT = "RUB"

NUMERIC_COLUMNS = [
    "FloorsTotal",
    "Phase",
    "Floor",
    "CeilingHeight",
    "TotalArea",
    "AreaWithoutBalcony",
    "LivingArea",
    "KitchenArea",
    "HallwayArea",
]

CATEGORICAL_COLUMNS = [
    "Class",
    "BuildingType",
    "PropertyType",
    "PropertyCategory",
    "Apartments",
    "Finishing",
    "ApartmentOption",
    "Mortgage",
    "Subsidies",
    "Layout",
]

# Ordered categories as they appear in the source data. The order is the
# model's ordinal contract; changing it invalidates saved encoders.
ORDINAL_COLUMNS = ["Class", "Finishing"]
ORDINAL_CATEGORIES: dict[str, list[str]] = {
    "Class": ["Эконом", "Комфорт", "Бизнес", "Элит"],
    "Finishing": [
        "Нет данных",
        "Без отделки",
        "Подчистовая",
        "Чистовая",
        "С мебелью (частично)",
        "С мебелью",
    ],
}

NOMINAL_COLUMNS = [
    "BuildingType",
    "PropertyType",
    "PropertyCategory",
    "Apartments",
    "ApartmentOption",
    "Mortgage",
    "Subsidies",
    "Layout",
]

MEAN_ENCODING_COLUMNS = ["District"]

# The eight raw fields the final model consumes. The app asks only for these.
# Floor is recorded in the source data but is not a selected model feature; it
# is filled from the training default when absent.
MODEL_RAW_FEATURES = [
    "TotalArea",
    "FloorsTotal",
    "Phase",
    "CeilingHeight",
    "Class",
    "Finishing",
    "District",
    "PropertyType",
]

# The encoders still require these columns; the pipeline fills them from the
# training defaults so users never see irrelevant inputs.
OPTIONAL_RAW_FEATURES = [
    col
    for col in NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + ["District"]
    if col not in MODEL_RAW_FEATURES
]

SCALING_CONFIG: dict[str, dict[str, list[str]]] = {
    "minmax": {"columns": ["Class", "Phase", "Finishing"]},
    "standard": {"columns": ["TotalArea", "CeilingHeight", "FloorsTotal", "District"]},
}

BASE_SELECTED_FEATURES = [
    "TotalArea",
    "Class",
    "CeilingHeight",
    "FloorsTotal",
    "Phase",
    "Finishing",
    "District",
]
PROPERTY_TYPE_PREFIX = "PropertyType_"

DISTRICT_SUMMARY_COLUMNS = [
    "District",
    "listings",
    "median_price",
    "median_price_per_sqm",
    "median_area",
    "dominant_class",
]

FEATURE_LABELS: dict[str, str] = {
    "TotalArea": "Total area",
    "FloorsTotal": "Floors total",
    "Phase": "Phase",
    "Floor": "Floor",
    "CeilingHeight": "Ceiling height",
    "Class": "Class",
    "Finishing": "Finishing",
    "District": "District",
    "PropertyType": "Property type",
    "AreaWithoutBalcony": "Area without balcony",
    "LivingArea": "Living area",
    "KitchenArea": "Kitchen area",
    "HallwayArea": "Hallway area",
    "BuildingType": "Building type",
    "PropertyCategory": "Property category",
    "Apartments": "Apartments",
    "ApartmentOption": "Apartment option",
    "Mortgage": "Mortgage",
    "Subsidies": "Subsidies",
    "Layout": "Layout",
    TARGET_COLUMN: "Total cost",
}

_DEFINITIONS: dict[str, dict[str, str]] = {
    "District": {
        "description": "Moscow district or settlement where the building is located",
        "data_type": "Categorical",
        "specific_type": "Nominal (high cardinality)",
    },
    "Class": {
        "description": "Property class (economy, comfort, business, elite)",
        "data_type": "Categorical",
        "specific_type": "Ordinal",
    },
    "BuildingType": {
        "description": "Construction technology of the building",
        "data_type": "Categorical",
        "specific_type": "Nominal",
    },
    "FloorsTotal": {
        "description": "Total number of floors in the building",
        "data_type": "Numerical",
        "specific_type": "Discrete",
    },
    "Phase": {
        "description": "Construction phase within the development",
        "data_type": "Numerical",
        "specific_type": "Discrete",
    },
    "Floor": {
        "description": "Floor of the apartment",
        "data_type": "Numerical",
        "specific_type": "Discrete",
    },
    "PropertyType": {
        "description": "Room count and layout type (studio, 1-7 rooms, euro layouts)",
        "data_type": "Categorical",
        "specific_type": "Nominal",
    },
    "PropertyCategory": {
        "description": "Category of the property (apartment building, apart-hotel, etc.)",
        "data_type": "Categorical",
        "specific_type": "Nominal",
    },
    "Apartments": {
        "description": "Whether the unit is classified as an apartment rather than a flat",
        "data_type": "Categorical",
        "specific_type": "Nominal (binary)",
    },
    "Finishing": {
        "description": "Level of interior finishing",
        "data_type": "Categorical",
        "specific_type": "Ordinal",
    },
    "ApartmentOption": {
        "description": "New-build purchase or resale assignment",
        "data_type": "Categorical",
        "specific_type": "Nominal (binary)",
    },
    "Mortgage": {
        "description": "Whether a mortgage is available for the unit",
        "data_type": "Categorical",
        "specific_type": "Nominal (binary)",
    },
    "Subsidies": {
        "description": "Whether a subsidy is available for the unit",
        "data_type": "Categorical",
        "specific_type": "Nominal (binary)",
    },
    "Layout": {
        "description": "Whether the unit has a layout plan",
        "data_type": "Categorical",
        "specific_type": "Nominal (binary)",
    },
    "CeilingHeight": {
        "description": "Ceiling height in metres",
        "data_type": "Numerical",
        "specific_type": "Continuous",
    },
    "TotalArea": {
        "description": "Total apartment area in square metres",
        "data_type": "Numerical",
        "specific_type": "Continuous",
    },
    "AreaWithoutBalcony": {
        "description": "Area excluding balconies in square metres",
        "data_type": "Numerical",
        "specific_type": "Continuous",
    },
    "LivingArea": {
        "description": "Living area in square metres",
        "data_type": "Numerical",
        "specific_type": "Continuous",
    },
    "KitchenArea": {
        "description": "Kitchen area in square metres",
        "data_type": "Numerical",
        "specific_type": "Continuous",
    },
    "HallwayArea": {
        "description": "Hallway area in square metres",
        "data_type": "Numerical",
        "specific_type": "Continuous",
    },
    TARGET_COLUMN: {
        "description": "Listed apartment price in roubles (target variable)",
        "data_type": "Numerical",
        "specific_type": "Continuous",
    },
}


def get_feature_definitions() -> dict[str, dict[str, str]]:
    """Return the data dictionary rendered by the app's About tab."""
    return {name: dict(meta) for name, meta in _DEFINITIONS.items()}


def display_feature(name: str) -> str:
    """Turn a model column name into a label that reads well in charts."""
    if name.startswith(PROPERTY_TYPE_PREFIX):
        return f"Property type · {name.removeprefix(PROPERTY_TYPE_PREFIX)}"
    return FEATURE_LABELS.get(name, name)
