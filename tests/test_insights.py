import pandas as pd

from samolet.analytics import error_by_price_band
from samolet.schema import TARGET_COLUMN


def test_error_bands_have_expected_columns():
    frame = pd.DataFrame(
        {
            "TotalArea": [50.0] * 8,
            TARGET_COLUMN: [1_000_000 * i for i in range(1, 9)],
        }
    )
    predictions = [1_100_000 * i for i in range(1, 9)]
    bands = error_by_price_band(frame, predictions, n_bands=2)
    assert {"price_band", "listings", "mae", "mape", "median_actual"} <= set(
        bands.columns
    )
    assert bands["listings"].sum() == 8
