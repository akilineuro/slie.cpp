import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class DriftTests(unittest.TestCase):
    def test_matching(self):
        from slie_cpp.edit_drift import matched_scales
        a = {"x": np.array([[3., 0]]), "y": np.array([[4.]])}
        b = {"x": np.array([[6., 0]]), "y": np.array([[-8.]])}
        info, cases = matched_scales(a, b)
        self.assertEqual(info["total"], [5., 10.])
        self.assertEqual(info["cosines"]["y"], -1.)
        self.assertEqual(len(cases), 14)
        with self.assertRaises(ValueError):
            matched_scales(a, dict(b, x=np.array([[0., 6.]])))

    def test_distribution(self):
        from slie_cpp.edit_drift import distribution_drift
        self.assertEqual(distribution_drift([1, 2], [3, 4]), dict(flip=False, js=0))
        opposite = distribution_drift([1000, 0], [0, 1000])
        self.assertTrue(opposite["flip"])
        self.assertAlmostEqual(opposite["js"], np.log(2))
        with self.assertRaises(ValueError):
            distribution_drift([1, 2], [1, np.nan])

    def test_decomposition(self):
        from slie_cpp.edit_drift import effects
        result = effects([[[0], [1]], [[2], [5]]])
        self.assertEqual(result["direction"][0], 3)
        self.assertEqual(result["size"][0], 2)
        self.assertEqual(result["interaction"][0], 2)
        np.testing.assert_allclose(result["direction"] + result["size"], result["total"])
