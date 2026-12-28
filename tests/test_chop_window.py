"""Regression tests for the choppiness-index window constraint."""

import unittest

import pandas as pd

from stockstats import wrap


class ChoppinessWindowTest(unittest.TestCase):
    def bars(self):
        return wrap(pd.DataFrame({
            'open': [1, 2, 3],
            'high': [2, 3, 4],
            'low': [0, 1, 2],
            'close': [1, 2, 3],
            'volume': [10, 11, 12],
        }))

    def test_nonpositive_and_unit_windows_are_rejected(self):
        for window in (-1, 0, 1):
            with self.subTest(window=window):
                with self.assertRaisesRegex(ValueError, 'at least 2'):
                    self.bars()[f'chop_{window}']

    def test_two_bar_window_remains_supported(self):
        result = self.bars()['chop_2']
        self.assertAlmostEqual(result.iloc[1], 41.50374992788438)
