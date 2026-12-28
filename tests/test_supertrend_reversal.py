import pandas as pd

from stockstats import wrap


def test_supertrend_switches_to_upper_band_after_lower_break():
    close = pd.Series([100.0, 110.0, 180.0, 50.0])
    candles = {"close": close, "high": close + 1, "low": close - 1}
    prices = pd.DataFrame(candles)
    stock = wrap(prices)
    trend = stock["supertrend_1"]

    assert trend.iloc[2] == stock["supertrend_lb_1"].iloc[2]
    assert trend.iloc[3] == stock["supertrend_ub_1"].iloc[3]


def test_supertrend_initial_bands_use_first_price_bar():
    prices = pd.DataFrame({"close": [100.0], "high": [101.0], "low": [99.0]})
    stock = wrap(prices)
    assert stock["supertrend_ub_1"].iloc[0] == 106.0
    assert stock["supertrend_lb_1"].iloc[0] == 94.0
    assert stock["supertrend_1"].iloc[0] == 106.0
