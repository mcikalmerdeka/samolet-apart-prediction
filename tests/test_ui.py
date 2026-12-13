import altair as alt
import pandas as pd

from samolet.ui import (
    class_mix_chart,
    distribution_chart,
    district_benchmark_chart,
    error_band_chart,
    fmt_percent,
    fmt_rub,
    fmt_rub_compact,
    fmt_sqm,
    importance_chart,
    price_vs_actual_chart,
    residual_chart,
    sensitivity_chart,
)


def test_formatters():
    assert fmt_rub(1_234_567) == "1,234,567 ₽"
    assert fmt_rub_compact(12_345_678) == "₽ 12.35M"
    assert fmt_percent(0.9786) == "97.9%"
    assert fmt_sqm(54.3) == "54.3 m²"


def test_charts_serialise():
    frame = pd.DataFrame(
        {
            "actual": [1.0, 2.0],
            "predicted": [1.1, 1.9],
            "residual": [0.1, -0.1],
            "column": [1.0, 2.0],
            "District": ["A", "B"],
            "median_price_per_sqm": [1.0, 2.0],
            "price_band": ["low", "high"],
            "mape": [0.1, 0.2],
            "Class": ["Комфорт", "Бизнес"],
        }
    )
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
