import unittest
try:
    import numpy as np
except ModuleNotFoundError:
    raise unittest.SkipTest("forecast feedback requires NumPy")

from slie_cpp.repair_leads import ForecastFeedback


class ForecastTests(unittest.TestCase):
    def test_quadratic_matches_exhaustive_vocabulary(self):
        rng = np.random.default_rng(112)
        scratch = ForecastFeedback(np.array([3.,-4.]))
        truth = np.full(63,np.inf)
        for i in range(3):
            z,d,c = rng.normal(size=(3,200))
            z[i] += 12.
            scratch.capture(i,i,z,d)
            scratch.observe(i,z+.4*d+.16*c,.4)
            for j,t in enumerate(scratch.fractions):
                scores = z+t*d+t*t*c
                truth[j] = min(truth[j],scores[i]-np.max(np.delete(scores,i)))
        np.testing.assert_allclose(scratch.minimum,truth)
        delta, info = scratch.correction(.4,3)
        self.assertAlmostEqual(info["predicted_min"],float(truth.max()))
        np.testing.assert_allclose(delta,(info["fraction"]-.4)*np.array([3.,-4.]))

    def test_memory_limit_discards_partial_data(self):
        scratch = ForecastFeedback(np.ones(3),budget=32)
        scratch.capture(0,0,np.ones(2),np.ones(2))
        self.assertEqual(len(scratch.records),1)
        scratch.capture(1,0,np.ones(2),np.ones(2))
        self.assertFalse(scratch.records)
        with self.assertRaises(ValueError):
            scratch.correction(.2,2)

    def test_missing_and_invalid_measurements(self):
        scratch = ForecastFeedback(np.ones(2))
        scratch.capture(0,0,[1.,2.],[1.,2.])
        with self.assertRaises(ValueError):
            scratch.correction(.2,1)
        with self.assertRaises(ValueError):
            scratch.observe(0,[1.,np.nan],.2)
