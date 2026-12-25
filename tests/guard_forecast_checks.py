"""Optional NumPy tests for the offline full-vocabulary forecast."""

import unittest
from types import SimpleNamespace

import numpy as np
from slie_cpp.guard_coverage import forecast, margins


class Forecast(unittest.TestCase):
    def setUp(self):
        self.bank = SimpleNamespace(prefixes=((1,), (2,), (3,), (4,)), limit=2)
        self.base = np.array(
            [[9.0, 8.0, 0.0], [1.0, 6.0, 0.0], [2.0, 3.0, 0.0], [1.0, 4.0, 0.0]]
        )

    def test_new_rival_and_ties(self):
        change = np.zeros_like(self.base)
        change[1, 2] = 8
        change[2, 0] = 1
        change[0, 1] = 1
        result = forecast(self.bank, self.base, change)
        self.assertEqual(result["parent_margin"], [0, 2])
        self.assertEqual(result["edit_margin"], [1, 2])
        self.assertEqual(result["warnings"], [1, 2])
        self.assertEqual(result["deficit"], [0, 2, 0, -3])
        self.assertEqual(result, forecast(self.bank, self.base, change))

    def test_shapes_and_nonfinite(self):
        for bad in [self.base[:1], self.base[:, :2], np.full_like(self.base, np.nan)]:
            with self.assertRaises(ValueError):
                forecast(self.bank, self.base, bad)
        for bad in [[1], [-1] * 4, [3] * 4, [1.0] * 4]:
            with self.assertRaises(ValueError):
                margins(self.base, bad)
