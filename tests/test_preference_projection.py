import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("requires numpy")

from slie_cpp.preference_projection import directions


class ProjectionTests(unittest.TestCase):
    def test_shared_bias_removed_at_equal_norm(self):
        common = np.array([[8., 0., 0.], [0., 1., 0.]] * 2)
        sensitivity = np.array([1., 0., 1.])
        jac = np.stack((common + sensitivity, common - sensitivity), axis=1)
        original = jac.copy()
        arms, stats = directions(jac)
        self.assertEqual(stats["rank"], 2)
        for unit in arms.values():
            self.assertAlmostEqual(np.linalg.norm(unit), 1.)
        self.assertGreater((jac @ arms["raw"])[0, 1], 0.)
        np.testing.assert_allclose(jac @ arms["projected"], [[1., -1.]] * 4)
        np.testing.assert_array_equal(jac, original)

    def test_no_bias_and_prompt_exchange(self):
        jac = np.array([[[2., 1.], [-2., -1.]]] * 2)
        arms, stats = directions(jac)
        self.assertEqual(stats["rank"], 0)
        np.testing.assert_allclose(arms["raw"], arms["projected"])
        flipped, _ = directions(jac[:, ::-1])
        np.testing.assert_allclose(arms["projected"], -flipped["projected"])

    def test_cannot_separate(self):
        for jac in (np.ones((2,2,1)), np.array([[[3.,0.],[1.,0.]]] * 2),
                    np.zeros((0,2,3)), np.zeros((3,2,3)), np.zeros((2,1,3)),
                    np.full((2,2,1), np.nan)):
            with self.assertRaises(ValueError):
                directions(jac)

    def test_projection_is_local(self):
        source = np.array([[[3.,1.],[1.,-1.]]] * 2)
        projected = directions(source)[0]["projected"]
        unseen = np.array([[1.,-1.],[-1.,-3.]])
        self.assertTrue(np.all(unseen @ projected < 0))
