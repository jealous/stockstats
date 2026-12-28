import pandas as pd

from stockstats import wrap


def test_supertrend_switches_back_to_upper_band_after_price_breaks_lower_band():
    close = pd.Series([100.0, 110.0, 180.0, 50.0])
    stock = wrap(pd.DataFrame({"close": close, "high": close + 1, "low": close - 1}))
    trend = stock["supertrend_1"]

    assert trend.iloc[2] == stock["supertrend_lb_1"].iloc[2]
    assert trend.iloc[3] == stock["supertrend_ub_1"].iloc[3]


def test_supertrend_initial_bands_use_first_price_bar():
    stock = wrap(pd.DataFrame({"close": [100.0], "high": [101.0], "low": [99.0]}))
    assert stock["supertrend_ub_1"].iloc[0] == 106.0
    assert stock["supertrend_lb_1"].iloc[0] == 94.0
    assert stock["supertrend_1"].iloc[0] == 106.0
