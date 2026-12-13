"""Individual apartment prediction view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from samolet.analytics import (
    district_context,
    price_interval,
    price_per_sqm,
    sensitivity_table,
    validate_apartment,
)
from samolet.schema import ORDINAL_CATEGORIES
from samolet.ui import fmt_rub, fmt_rub_compact, sensitivity_chart

RESULT_KEY = "predict_result"

EXAMPLE_COMFORT = {
    "predict_area": 54.0,
    "predict_ceiling": 2.70,
    "predict_floor": 7,
    "predict_floors": 17,
    "predict_phase": 1,
    "predict_class": "Комфорт",
    "predict_property_type": "2 ккв",
    "predict_finishing": "Чистовая",
}

EXAMPLE_BUSINESS = {
    "predict_area": 78.0,
    "predict_ceiling": 3.00,
    "predict_floor": 12,
    "predict_floors": 24,
    "predict_phase": 2,
    "predict_class": "Бизнес",
    "predict_property_type": "3 ккв (Евро)",
    "predict_finishing": "Подчистовая",
}


def _load_example(example: dict[str, object]) -> None:
    for key, value in example.items():
        st.session_state[key] = value
    st.session_state.pop(RESULT_KEY, None)


def _index_of(options: list, value: object) -> int:
    return options.index(value) if value in options else 0


def _district_caption(district: str, district_summary: pd.DataFrame) -> str:
    context = district_context(district, district_summary)
    if context is None:
        return "No benchmark available for this district."
    return (
        f"{int(context['listings']):,} training listings · "
        f"median {fmt_rub(context['median_price'])} · "
        f"{fmt_rub(context['median_price_per_sqm'])}/m²"
    )


def _build_raw_row(
    area: float,
    ceiling: float,
    floor: int,
    floors_total: int,
    phase: int,
    district: str,
    class_option: str,
    property_type: str,
    finishing: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "TotalArea": float(area),
                "FloorsTotal": int(floors_total),
                "Phase": int(phase),
                "Floor": int(floor),
                "CeilingHeight": float(ceiling),
                "Class": class_option,
                "Finishing": finishing,
                "District": district,
                "PropertyType": property_type,
            }
        ]
    )


def _render_result(bundle, result: dict) -> None:
    st.markdown("### Estimate")

    with st.container(horizontal=True):
        st.metric("Estimated price", fmt_rub(result["prediction"]), border=True)
        st.metric("Price per m²", fmt_rub(result["price_per_sqm"]), border=True)
        st.metric(
            "Likely range (80%)",
            f"{fmt_rub_compact(result['low'])} – {fmt_rub_compact(result['high'])}",
            border=True,
        )

    context = result["context"]
    if context is not None and float(context["median_price_per_sqm"]) > 0:
        delta = (
            result["price_per_sqm"] / float(context["median_price_per_sqm"]) - 1
        ) * 100
        st.caption(
            f"{delta:+.1f}% versus the {result['district']} median price per m² "
            f"({fmt_rub(context['median_price_per_sqm'])}/m²)."
        )
    else:
        st.caption("No district benchmark is available for this location.")

    with st.container(border=True):
        st.markdown("**What moves this estimate**")
        st.altair_chart(
            sensitivity_chart(result["sensitivity"]), width="stretch"
        )
        st.caption(
            "Each bar sets one field to its typical training value and re-scores "
            "the apartment. It is a sensitivity check, not an additive explanation."
        )

    with st.expander("Model input"):
        st.markdown("**Apartment**")
        st.dataframe(result["raw"], hide_index=True)
        st.markdown("**Model matrix after encoding and scaling**")
        st.dataframe(result["model_input"], hide_index=True)


def render_predict_tab(
    bundle, pipeline, train_reference: pd.DataFrame, district_summary: pd.DataFrame
) -> None:
    st.markdown(
        "Estimate one apartment from the fields that actually move the price. "
        "Fields the model ignores are filled from training defaults behind the scenes."
    )

    with st.container(horizontal=True):
        st.button(
            "Comfort 2-room example",
            icon=":material/check_circle:",
            type="tertiary",
            on_click=_load_example,
            args=(EXAMPLE_COMFORT,),
        )
        st.button(
            "Business 3-room example",
            icon=":material/business_center:",
            type="tertiary",
            on_click=_load_example,
            args=(EXAMPLE_BUSINESS,),
        )

    metadata = bundle.metadata
    defaults = metadata["input_defaults"]
    ranges = metadata["input_ranges"]
    districts = bundle.categorical_values["District"]
    property_types = bundle.categorical_values["PropertyType"]
    classes = ORDINAL_CATEGORIES["Class"]
    finishings = ORDINAL_CATEGORIES["Finishing"]

    with st.form("predict_form", border=True):
        left, right = st.columns(2, gap="large")

        with left:
            st.markdown("**Layout**")
            area = st.number_input(
                "Total area (m²)",
                min_value=float(ranges["TotalArea"]["min"]),
                max_value=float(ranges["TotalArea"]["max"]),
                value=float(defaults["TotalArea"]),
                step=1.0,
                format="%.1f",
                key="predict_area",
            )
            ceiling = st.number_input(
                "Ceiling height (m)",
                min_value=float(ranges["CeilingHeight"]["min"]),
                max_value=float(ranges["CeilingHeight"]["max"]),
                value=float(defaults["CeilingHeight"]),
                step=0.05,
                format="%.2f",
                key="predict_ceiling",
            )
            floor = st.number_input(
                "Floor",
                min_value=0,
                max_value=int(ranges["FloorsTotal"]["max"]),
                value=int(round(defaults["Floor"])),
                step=1,
                key="predict_floor",
            )
            floors_total = st.number_input(
                "Total floors in the building",
                min_value=1,
                max_value=int(ranges["FloorsTotal"]["max"]),
                value=int(round(defaults["FloorsTotal"])),
                step=1,
                key="predict_floors",
            )
            phase = st.number_input(
                "Construction phase",
                min_value=int(ranges["Phase"]["min"]),
                max_value=int(ranges["Phase"]["max"]),
                value=int(round(defaults["Phase"])),
                step=1,
                key="predict_phase",
            )

        with right:
            st.markdown("**Property and location**")
            district = st.selectbox(
                "District",
                districts,
                index=_index_of(districts, defaults["District"]),
                key="predict_district",
            )
            st.caption(_district_caption(district, district_summary))
            class_option = st.segmented_control(
                "Class",
                classes,
                default=st.session_state.get("predict_class", defaults["Class"]),
                key="predict_class",
            )
            property_type = st.selectbox(
                "Property type",
                property_types,
                index=_index_of(property_types, defaults["PropertyType"]),
                key="predict_property_type",
            )
            finishing = st.selectbox(
                "Finishing",
                finishings,
                index=_index_of(finishings, defaults["Finishing"]),
                key="predict_finishing",
            )

        submitted = st.form_submit_button(
            "Estimate price",
            type="primary",
            icon=":material/bolt:",
            key="predict_submit",
        )

    if submitted:
        chosen_class = class_option or defaults["Class"]
        errors = validate_apartment(area, ceiling, floor, floors_total)
        if errors:
            st.error("\n".join(errors))
        else:
            raw = _build_raw_row(
                area,
                ceiling,
                floor,
                floors_total,
                phase,
                district,
                chosen_class,
                property_type,
                finishing,
            )
            try:
                model_input = pipeline.transform(raw)
                prediction = float(bundle.model.predict(model_input)[0])
                low, high = price_interval(bundle.model, model_input)
                sensitivity = sensitivity_table(
                    bundle.model, pipeline, raw, defaults
                )
            except Exception as exc:  # surface the real reason instead of a blank page
                st.error(f"Could not score this apartment: {exc}")
            else:
                st.session_state[RESULT_KEY] = {
                    "prediction": prediction,
                    "low": low,
                    "high": high,
                    "price_per_sqm": price_per_sqm(prediction, float(area)),
                    "context": district_context(district, district_summary),
                    "sensitivity": sensitivity,
                    "raw": raw,
                    "model_input": model_input,
                    "district": district,
                }

    result = st.session_state.get(RESULT_KEY)
    if result is None:
        st.caption("Submit the form to estimate a price.")
        return

    _render_result(bundle, result)
