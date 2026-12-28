import pandas as pd
import pytest

from financetoolkit.technicals.overlap.overlap_model import get_volume_weighted_average_price


@pytest.mark.parametrize("anchor", ["2024-03-11", "2024-03-11T13:30:00Z"])
def test_vwap_date_anchor_on_exchange_timezone(anchor):
    index = pd.to_datetime(["2024-03-08 15:59", "2024-03-11 09:30", "2024-03-11 09:31"]).tz_localize(
        "America/New_York"
    )
    price = pd.Series([100.0, 110.0, 120.0], index=index)
    volume = pd.Series([50.0, 1.0, 3.0], index=index)

    result = get_volume_weighted_average_price(price, price, price, volume, window=2, anchor=anchor)

    pd.testing.assert_series_equal(result, pd.Series([float("nan"), 110.0, 117.5], index=index))
