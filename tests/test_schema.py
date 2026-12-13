import samolet.schema as schema


def test_model_and_optional_features_partition_raw_fields():
    raw = set(schema.NUMERIC_COLUMNS) | set(schema.CATEGORICAL_COLUMNS) | {"District"}
    assert set(schema.MODEL_RAW_FEATURES) | set(schema.OPTIONAL_RAW_FEATURES) == raw
    assert not set(schema.MODEL_RAW_FEATURES) & set(schema.OPTIONAL_RAW_FEATURES)
    assert len(schema.MODEL_RAW_FEATURES) == 8
    assert len(schema.OPTIONAL_RAW_FEATURES) == 12


def test_floor_is_recorded_but_not_a_model_input():
    assert "Floor" not in schema.MODEL_RAW_FEATURES
    assert "Floor" in schema.OPTIONAL_RAW_FEATURES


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
    expected = (
        set(schema.NUMERIC_COLUMNS)
        | set(schema.CATEGORICAL_COLUMNS)
        | {"District", schema.TARGET_COLUMN}
    )
    assert set(definitions) == expected
    assert all(
        {"description", "data_type", "specific_type"} <= set(meta)
        for meta in definitions.values()
    )


def test_display_feature_strips_property_type_prefix():
    assert schema.display_feature("PropertyType_2 ккв") == "Property type · 2 ккв"
    assert schema.display_feature("District") == "District"
