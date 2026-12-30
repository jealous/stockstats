import pandas as pd

from stockstats import wrap


def test_supertrend_switches_to_upper_band_after_lower_break():
    close = pd.Series([100.0, 110.0, 180.0, 50.0])
    candles = {"close": close, "high": close + 1, "low": close - 1}
    prices = pd.DataFrame(candles)
    stock = wrap(prices)
    trend = stock["supertrend_1"]

    assert trend.iloc[1] == stock["supertrend_lb_1"].iloc[1] == 94.0
    assert trend.iloc[2] == stock["supertrend_lb_1"].iloc[2]
    assert trend.iloc[3] == stock["supertrend_ub_1"].iloc[3]


def test_supertrend_initial_bands_use_first_price_bar():
    prices = pd.DataFrame({"close": [100.0], "high": [101.0], "low": [99.0]})
    stock = wrap(prices)
    assert stock["supertrend_ub_1"].iloc[0] == 106.0
    assert stock["supertrend_lb_1"].iloc[0] == 94.0
    assert stock["supertrend_1"].iloc[0] == 106.0


def test_supertrend_recovers_after_missing_first_bar():
    close = pd.Series([None, 100., 101., 102.])
    stock = wrap(pd.DataFrame({
        "close": close, "high": close + 1, "low": close - 1,
    }))
    trend = stock["supertrend_1"]
    assert pd.isna(trend.iloc[0])
    assert trend.iloc[1:].tolist() == [106., 106., 106.]


def test_supertrend_ignores_incomplete_leading_bars():
    prices = pd.DataFrame({
        "close": [None, None, 100., 101., 110.],
        "high": [None, 200., 101., 102., 111.],
        "low": [None, 50., 99., 100., 109.],
    }, index=pd.date_range("2024-01-01", periods=5))
    stock = wrap(prices)
    expected = wrap(prices.iloc[2:])
    for name in ("supertrend", "supertrend_ub", "supertrend_lb"):
        assert stock[name].iloc[:2].isna().all()
        pd.testing.assert_series_equal(stock[name].iloc[2:], expected[name])


def test_supertrend_without_a_complete_bar():
    stock = wrap(pd.DataFrame({
        "close": [float("nan"), 100.],
        "high": [101., float("nan")],
        "low": [99., 99.],
    }))
    for name in ("supertrend_1", "supertrend_ub_1", "supertrend_lb_1"):
        assert stock[name].isna().all()
