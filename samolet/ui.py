"""Formatting and Altair chart builders shared by the Streamlit views."""

from __future__ import annotations

import altair as alt
import pandas as pd

ACCENT = "#C2410C"
POSITIVE = "#0F766E"
NEGATIVE = "#C2410C"
MUTED = "#78716C"


def fmt_rub(value: float) -> str:
    return f"{value:,.0f} ₽"


def fmt_rub_compact(value: float) -> str:
    value = float(value)
    if abs(value) >= 1_000_000:
        return f"₽ {value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"₽ {value / 1_000:.0f}K"
    return f"₽ {value:,.0f}"


def fmt_percent(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def fmt_sqm(value: float) -> str:
    return f"{value:,.1f} m²"


def price_vs_actual_chart(frame: pd.DataFrame) -> alt.Chart:
    top = float(max(frame["actual"].max(), frame["predicted"].max()))
    line = pd.DataFrame({"x": [0.0, top], "y": [0.0, top]})

    points = (
        alt.Chart(frame)
        .mark_circle(size=45, opacity=0.55, color=ACCENT)
        .encode(
            x=alt.X("actual:Q", title="Actual price (₽)"),
            y=alt.Y("predicted:Q", title="Predicted price (₽)"),
            tooltip=[
                alt.Tooltip("actual:Q", title="Actual", format=",.0f"),
                alt.Tooltip("predicted:Q", title="Predicted", format=",.0f"),
            ],
        )
    )
    diagonal = (
        alt.Chart(line)
        .mark_line(color=MUTED, strokeDash=[5, 4], strokeWidth=1.5)
        .encode(x="x:Q", y="y:Q")
    )
    return (points + diagonal).properties(height=320)


def residual_chart(frame: pd.DataFrame) -> alt.Chart:
    points = (
        alt.Chart(frame)
        .mark_circle(size=35, opacity=0.45, color=POSITIVE)
        .encode(
            x=alt.X("predicted:Q", title="Predicted price (₽)"),
            y=alt.Y("residual:Q", title="Residual (₽)"),
            tooltip=[
                alt.Tooltip("predicted:Q", title="Predicted", format=",.0f"),
                alt.Tooltip("residual:Q", title="Residual", format=",.0f"),
            ],
        )
    )
    zero = (
        alt.Chart(pd.DataFrame({"y": [0.0]}))
        .mark_rule(color=MUTED, strokeDash=[4, 4])
        .encode(y="y:Q")
    )
    return (points + zero).properties(height=320)


def importance_chart(
    table: pd.DataFrame,
    value_col: str = "importance",
    label_col: str = "label",
) -> alt.Chart:
    order = table.sort_values(value_col, ascending=False)[label_col].tolist()
    return (
        alt.Chart(table)
        .mark_bar(cornerRadius=3, color=ACCENT)
        .encode(
            x=alt.X(f"{value_col}:Q", title="Importance"),
            y=alt.Y(f"{label_col}:N", title=None, sort=order),
            tooltip=[
                alt.Tooltip(f"{label_col}:N", title="Feature"),
                alt.Tooltip(f"{value_col}:Q", title="Importance", format=".4f"),
            ],
        )
        .properties(height=alt.Step(28))
    )


def sensitivity_chart(table: pd.DataFrame) -> alt.Chart:
    order = table.sort_values("delta", key=lambda s: s.abs(), ascending=False)[
        "label"
    ].tolist()
    return (
        alt.Chart(table)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("delta:Q", title="Prediction change (₽)"),
            y=alt.Y("label:N", title=None, sort=order),
            color=alt.condition(
                "datum.delta >= 0", alt.value(POSITIVE), alt.value(NEGATIVE)
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Field"),
                alt.Tooltip("delta:Q", title="Change", format=",.0f"),
                alt.Tooltip("input:N", title="This apartment"),
                alt.Tooltip("default:N", title="Typical value"),
            ],
        )
        .properties(height=alt.Step(30))
    )


def district_benchmark_chart(
    table: pd.DataFrame, metric: str = "median_price_per_sqm"
) -> alt.Chart:
    return (
        alt.Chart(table)
        .mark_bar(cornerRadius=3, color="#1F3A5F")
        .encode(
            x=alt.X(f"{metric}:Q", title="Median price per m² (₽)"),
            y=alt.Y("District:N", title=None, sort="-x"),
            tooltip=[
                alt.Tooltip("District:N", title="District"),
                alt.Tooltip(f"{metric}:Q", title="Price per m²", format=",.0f"),
                alt.Tooltip("listings:Q", title="Listings", format=",.0f"),
            ],
        )
        .properties(height=alt.Step(24))
    )


def distribution_chart(frame: pd.DataFrame, column: str, bin_count: int = 30) -> alt.Chart:
    return (
        alt.Chart(frame)
        .mark_bar(color=ACCENT, opacity=0.85, cornerRadius=2)
        .encode(
            x=alt.X(f"{column}:Q", bin=alt.Bin(maxbins=bin_count), title=column),
            y=alt.Y("count():Q", title="Listings"),
            tooltip=[alt.Tooltip("count():Q", title="Listings")],
        )
        .properties(height=280)
    )


def error_band_chart(table: pd.DataFrame) -> alt.Chart:
    chart_frame = table.copy()
    chart_frame["mape_pct"] = chart_frame["mape"] * 100
    order = chart_frame["price_band"].tolist()
    return (
        alt.Chart(chart_frame)
        .mark_bar(cornerRadius=3, color=ACCENT)
        .encode(
            x=alt.X("price_band:N", title="Price band (₽)", sort=order),
            y=alt.Y("mape_pct:Q", title="MAPE (%)"),
            tooltip=[
                alt.Tooltip("price_band:N", title="Price band"),
                alt.Tooltip("mape_pct:Q", title="MAPE", format=".1f"),
                alt.Tooltip("listings:Q", title="Listings", format=",.0f"),
            ],
        )
        .properties(height=260)
    )


def class_mix_chart(frame: pd.DataFrame) -> alt.Chart:
    counts = frame["Class"].value_counts().rename_axis("Class").reset_index(name="listings")
    return (
        alt.Chart(counts)
        .mark_bar(cornerRadius=3, color="#B08D57")
        .encode(
            x=alt.X("listings:Q", title="Listings"),
            y=alt.Y("Class:N", title=None, sort="-x"),
            tooltip=["Class:N", "listings:Q"],
        )
        .properties(height=240)
    )
