import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    raise unittest.SkipTest("directional checks require NumPy")

from slie_cpp.repair_leads import winning_interval


class WinningInterval(unittest.TestCase):
    def test_strict_ties_and_changing_competitors(self):
        self.assertEqual(winning_interval([0,1,-3],[0,-4,4],0), (.25,.75,True,False))
        self.assertEqual(winning_interval([0,0],[1,0],0), (0,1,False,False))
        self.assertEqual(winning_interval([0,-1],[0,1],0), (0,1,True,True))
        self.assertIsNone(winning_interval([0,0],[1,1],0))
        self.assertIsNone(winning_interval([0,1,-1],[0,-2,2],0))

    def test_invalid_forecasts(self):
        for args in (([0,1],[0,0],-1),([0,1],[1],0),([0,1],[np.inf,1],0),
                     ([1,0],[0,0],True),([0,float("nan")],[1,2],0)):
            with self.assertRaises(ValueError):
                winning_interval(*args)

    def test_matches_dense_grid(self):
        rng = np.random.default_rng(37)
        for _ in range(100):
            scores, slopes = rng.normal(size=(2,7))
            t = np.linspace(.001,.999,101)
            logits = scores[:,None]+slopes[:,None]*t
            actual = logits[0] > logits[1:].max(axis=0)
            bounds = winning_interval(scores,slopes,0)
            expected = (np.zeros_like(actual) if bounds is None else
                        (t > bounds[0]) & (t < bounds[1]))
            np.testing.assert_array_equal(actual,expected)
