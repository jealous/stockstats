import numpy as np
import pandas as pd
import pytest

from stockstats import wrap

GAP = 12


def _stock(missing=()):
    rng = np.random.default_rng(0)
    close = 100.0 + rng.normal(size=60).cumsum()
    stock = pd.DataFrame({"high": close + 1.0, "low": close - 1.0,
                          "close": close})
    stock.loc[list(missing)] = np.nan
    return stock


def _aroon(stock, window, i):
    """Aroon oscillator of bar i by its definition"""
    bars = stock.loc[i - window:i]
    high_age = window - np.flatnonzero(bars["high"] == bars["high"].max())[-1]
    low_age = window - np.flatnonzero(bars["low"] == bars["low"].min())[-1]
    return 100.0 * (low_age - high_age) / window


@pytest.mark.parametrize("missing", [(), (GAP,), (GAP, GAP + 1, 30)])
def test_aroon_skips_missing_prices(missing):
    stock = _stock(missing)
    aroon = wrap(stock.copy())["aroon_10"]
    expected = [_aroon(stock, 10, i) for i in range(10, 60)]
    assert aroon.loc[10:].tolist() == pytest.approx(expected)


def test_aroon_in_a_steady_rise():
    """The oscillator is 100 while every bar makes a new high."""
    close = pd.Series(100.0 + np.arange(40))
    stock = pd.DataFrame({"high": close + 1.0, "low": close - 1.0,
                          "close": close})
    stock.loc[GAP] = np.nan
    aroon = wrap(stock)["aroon_10"]
    # The oldest bar of the window is the lowest, except when it is missing
    expected = pd.Series(100.0, index=range(10, 40))
    expected.loc[GAP] = 90.0
    expected.loc[GAP + 10] = 90.0
    assert aroon.loc[10:].tolist() == pytest.approx(expected.tolist())


def test_aroon_without_any_price_in_the_window():
    stock = _stock(range(20, 32))
    aroon = wrap(stock)["aroon_10"]
    assert np.isnan(aroon.loc[[30, 31]]).all()
    assert aroon.loc[32:].notna().all()
