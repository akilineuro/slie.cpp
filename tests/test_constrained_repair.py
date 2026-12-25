import unittest

from slie_cpp.constrained_repair import protected_update

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires training environment")
class ConstrainedRepair(unittest.TestCase):
    def test_preserve_and_repair(self):
        a = np.array([[1.0, 0.0, 0.0]])
        t = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        m = np.array([[1.0, -1.0], [0.0, 0.0]])
        snapshot = [x.copy() for x in (a, t, m)]
        d = protected_update(a, t, m, [0.0])
        np.testing.assert_allclose(t @ d.T, m, atol=1e-6)
        np.testing.assert_allclose(a @ d.T, 0, atol=1e-6)
        for before, after in zip(snapshot, (a, t, m), strict=True):
            np.testing.assert_array_equal(before, after)

    def test_prioritize_low_margin(self):
        d = protected_update(np.eye(2), np.ones((1, 2)), [[1.0]], [0.0, 10.0])
        self.assertLess(abs(d[0, 0]), abs(d[0, 1]))

    def test_invalid_inputs(self):
        for targets in (np.ones((2, 2)), np.zeros((2, 2)), np.full((2, 2), np.nan)):
            with self.assertRaises(ValueError):
                protected_update(np.eye(2), targets, np.eye(2), [0.0, 0.0])

    def test_expected_perturbation_cost(self):
        # Explicit average over all independent sign pairs, including ridge.
        a = np.array([[3.0, 4.0], [2.0, -1.0]])
        gaps = np.array([2.0, 4.0])
        t = np.array([[1.0, 2.0]])
        d = protected_update(a, t, np.array([[1.0]]), gaps, feature_noise=0.1)
        normalized = a / np.linalg.norm(a, axis=1, keepdims=True)
        weighted = normalized * (1 + 99 * np.exp(-gaps))[:, None]
        gram = np.eye(2) * 1e-3
        for x in (-0.1, 0.1):
            for y in (-0.1, 0.1):
                perturbed = weighted * [1 + x, 1 + y]
                gram += perturbed.T @ perturbed / 4
        basis = np.linalg.solve(gram, t.T)
        np.testing.assert_allclose(d, (basis / (t @ basis)).T, atol=1e-6)
        np.testing.assert_allclose(t @ d.T, 1.0, atol=1e-6)

    def test_invalid_noise(self):
        for noise in (-0.1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                protected_update(
                    np.eye(2), np.ones((1, 2)), [[1.0]], [0.0, 0.0], feature_noise=noise
                )

    def test_protect_common_output(self):
        from slie_cpp.constrained_repair import margin_direction, output_metric

        metric = output_metric(np.eye(2), [100, 1])
        raw = np.array([[1.0, -1.0]])
        step = margin_direction(raw, metric)
        self.assertLess(abs(step[0, 0]), abs(step[0, 1]))
        np.testing.assert_allclose(step @ raw.T, 1.0, atol=1e-6)
        self.assertLessEqual(np.linalg.norm(step), 2 / np.linalg.norm(raw))

    def test_direction_cap(self):
        from slie_cpp.constrained_repair import margin_direction

        raw = np.array([[1.0, 0.01]])
        step = margin_direction(raw, np.diag([1e-9, 1.0]))
        np.testing.assert_allclose(step @ raw.T, 1.0, atol=1e-6)
        self.assertAlmostEqual(
            float(np.linalg.norm(step)), 2 / np.linalg.norm(raw), places=5
        )

    def test_bad_exposure(self):
        from slie_cpp.constrained_repair import output_metric

        for x in ([-1, 2], [0], [1, np.nan]):
            with self.assertRaises(ValueError):
                output_metric(np.eye(2), x)
