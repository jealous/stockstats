import numpy as np
import pandas as pd
import pytest

from stockstats import wrap


def _stock():
    close = pd.Series(100.0 + 0.1 * np.arange(20))
    return pd.DataFrame({"high": close + 1.0, "low": close - 1.0,
                         "close": close})


def test_true_range_after_a_missing_close():
    stock = _stock()
    stock.loc[10, "close"] = np.nan
    # the range is 2 on every bar, whether or not a close is known
    assert wrap(stock)["tr"].tolist() == pytest.approx([2.0] * 20)
    assert wrap(stock)["atr_5"].tolist() == pytest.approx([2.0] * 20)


def test_true_range_after_a_missing_bar():
    stock = _stock()
    stock.loc[10] = np.nan
    true_range = wrap(stock)["tr"]
    assert true_range.loc[10] == 0.0
    assert true_range.drop(10).tolist() == pytest.approx([2.0] * 19)


def test_true_range_includes_the_gap_to_the_previous_close():
    stock = _stock()
    stock.loc[10:, ["high", "low", "close"]] += 5.0
    assert wrap(stock)["tr"].loc[10] == pytest.approx(6.1)


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_nullable_true_range_matches_float_after_gaps(dtype):
    prices = pd.DataFrame({
        "high": [11, 12, 21, None, 31, 36],
        "low": [9, 10, 19, None, 29, 34],
        "close": [10, None, 20, None, 30, 35],
    })
    stock = wrap(prices.astype(dtype))
    expected = wrap(prices.astype(float))
    assert stock["tr"].tolist() == [2, 2, 2, 0, 2, 6]
    pd.testing.assert_series_equal(stock["atr_3"], expected["atr_3"])
