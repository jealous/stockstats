import numpy as np
import pandas as pd
import pytest

from stockstats import wrap


def _stock(with_amount=False):
    close = 100.0 + 0.1 * np.arange(40) + np.tile([0.0, 0.4], 20)
    stock = pd.DataFrame({
        "open": close, "high": close + 1.0, "low": close - 1.0,
        "close": close, "volume": 1000.0})
    if with_amount:
        stock["amount"] = stock["close"] * stock["volume"]
    return stock


def _drop_price(stock, with_volume=True):
    stock = stock.copy()
    columns = ["open", "high", "low", "close"]
    if "amount" in stock:
        columns.append("amount")
    if not with_volume:
        columns.append("volume")
    stock.loc[25, columns] = np.nan
    return stock


@pytest.mark.parametrize("with_amount", [False, True])
def test_typical_price_stays_missing(with_amount):
    stock = _stock(with_amount)
    gap = wrap(_drop_price(stock))
    for name in ("tp", "middle"):
        assert np.isnan(gap[name].loc[25])
        pd.testing.assert_series_equal(
            pd.Series(gap[name].drop(25)),
            pd.Series(wrap(stock)[name].drop(25)))


@pytest.mark.parametrize("name, tolerance", [
    ("cci", 40), ("vwma", 0.2), ("vwma_5", 0.4), ("wt1", 10), ("wt2", 10),
    ("cr", 10), ("cr-ma1", 10), ("mfi", 0.1)])
def test_indicators_stay_close_after_a_missing_price(name, tolerance):
    """A price of zero moved CCI to -467, or CR from 120 to 690."""
    expected = wrap(_stock())[name]
    actual = wrap(_drop_price(_stock()))[name]
    difference = (actual - expected).loc[26:].abs()
    assert difference.max() < tolerance
    assert difference.notna().all()


def test_vwma_ignores_the_volume_without_a_price():
    stock = _stock()
    with_volume = wrap(_drop_price(stock))["vwma_5"]
    without_volume = wrap(_drop_price(stock, with_volume=False))["vwma_5"]
    pd.testing.assert_series_equal(pd.Series(with_volume),
                                   pd.Series(without_volume))
    prices = stock["close"].loc[[23, 24, 26, 27]]
    assert with_volume.loc[27] == pytest.approx(prices.mean())


def test_mad_skips_missing_values():
    values = [1.0, 2.0, np.nan, 6.0, 3.0]
    mad = wrap(pd.DataFrame({"close": values}))["close_3_mad"]
    assert mad.tolist() == pytest.approx([0.0, 0.0, 0.5, 2.0, 1.5])
