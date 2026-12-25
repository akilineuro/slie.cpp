"""Optional MLX regressions for offline edit forecasts."""

import unittest

import mlx.core as mx
import numpy as np
from slie_cpp.directions import EditSpace, project, protect_decisions

from experiments.decision_check import inspect_row
from experiments.decision_constraints import competitors
from experiments.direction_score import metrics


class Small:
    def __init__(self):
        self.candidates = {"w": mx.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])}

    def logits(self, w, tokens):
        return mx.tanh(w["w"] @ mx.array([0.25, -0.125]))


class Directions(unittest.TestCase):
    def test_finite_difference(self):
        net = Small()
        space = EditSpace(net, {"w": [0, 2, 5]})
        values = np.array([1.0, 3.0, 2.0])
        delta = space.expand(values)
        old, d = space.derivative([1], delta)

        def f(scale):
            return np.asarray(
                net.logits({"w": net.candidates["w"] + scale * delta["w"]}, [1])
            )

        np.testing.assert_allclose(old, f(0), atol=1e-6)
        np.testing.assert_allclose(d, (f(0.001) - f(-0.001)) / 0.002, atol=5e-5)
        rows = list(space.contrasts([1], np.array([10.0, 1.0, 2.0])))
        np.testing.assert_allclose(
            np.array(rows) @ values, [d[0] - d[2], d[0] - d[1]], atol=1e-6
        )
        projected, info = project(values, rows)
        self.assertEqual(info["rank"], 2)
        np.testing.assert_allclose(np.array(rows) @ projected, 0, atol=1e-6)
        self.assertGreater(info["norm_fraction"], 0)

    def test_reject(self):
        for bad in ([], [0, 0], [1.2], [6], [-1]):
            with self.assertRaises(ValueError):
                EditSpace(Small(), {"w": bad})
        for bad in ([], [[0, 0]], [[1, 0], [0, 1]], [[np.nan, 1]]):
            with self.assertRaises(ValueError):
                project([1, 2], bad)
        with self.assertRaises(ValueError):
            EditSpace(Small(), {"w": [1]}).expand([np.inf])

    def test_half_margin(self):
        guarded, info = protect_decisions([-3, 4], [[1, 0], [2, 0], [0, 0]], [2, 4, 0])
        np.testing.assert_allclose(guarded, [-1, 4])
        self.assertEqual(info["initial_violations"], 2)
        np.testing.assert_array_equal(
            protect_decisions([2, 4], [[1, 1]], [0])[0], [2, 4]
        )
        np.testing.assert_array_equal(
            protect_decisions([2, 4], [[0, 0]], [0])[0], [2, 4]
        )

    def test_nearest_feasible(self):
        # In two dimensions the nearest point lies inside, on an edge or at a vertex.
        rng = np.random.default_rng(326)
        for _ in range(24):
            normals = rng.normal(size=(5, 2))
            gaps = rng.uniform(0.1, 2, size=5)
            v = rng.normal(size=2) * 3
            floor = -gaps / 2
            candidates = [v, np.zeros(2)]
            for i, (a, b) in enumerate(zip(normals, floor, strict=True)):
                candidates.append(v + a * ((b - a @ v) / (a @ a)))
                for j in range(i):
                    candidates.append(np.linalg.solve(normals[[i, j]], floor[[i, j]]))
            feasible = [x for x in candidates if np.all(normals @ x >= floor - 1e-9)]
            expected = min(feasible, key=lambda x: np.linalg.norm(x - v))
            got, _ = protect_decisions(v, normals, gaps)
            np.testing.assert_allclose(got, expected, atol=1e-7)

    def test_invalid_guard(self):
        for margins in ([-1], [float("nan")], [0, 0], []):
            with self.assertRaises(ValueError):
                protect_decisions([1, 2], [[0, 1]], margins)
        for rows in ([[np.nan, 1]], [[1]], []):
            with self.assertRaises(ValueError):
                protect_decisions([1, 2], rows, [1])

    def test_late_rivals(self):
        first, rivals, gaps = competitors(
            np.array([4.0, 3.0, 2.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0, 3.0])
        )
        self.assertEqual(first, 0)
        self.assertEqual(rivals, [1, 2, 4])
        np.testing.assert_array_equal(gaps, [1, 2, 4])

    def test_native_crossings(self):
        parent = np.array([4.0, 3.0, 2.0, 1.0, 0.0])
        effect = np.array([0.0, 0.5, 0.0, 0.0, 0.0])
        observed = np.array([4.0, 3.6, 2.0, 5.0, 0.0])
        result = inspect_row(parent, effect, effect, observed)
        self.assertEqual(result["observed_floor_misses"], 1)
        self.assertEqual(result["outside_floor_misses"], 1)
        self.assertEqual(result["predicted_flip"], 0)
        self.assertEqual(result["actual_flip"], 1)
        self.assertEqual(result["third_flip"], 1)
        self.assertEqual(result["outside_flip"], 1)
        with self.assertRaises(ValueError):
            inspect_row(parent, effect, effect[:3], observed)

    def test_third_winner(self):
        x = np.array([[4, 3, 1], [4, 3, 2], [4, 3, 2]], dtype=float)
        d = np.array([[0, 0, 5], [0, 0, 0], [0, 2, 0]], dtype=float)
        actual = x + d
        actual[1, 1] = 6
        result = metrics(x, actual, d, np.array([0, 0, 1]))
        self.assertEqual(result["third_exact"], 1)
        self.assertEqual(result["caught"], 2)
        self.assertEqual(result["losses"], 2)
        self.assertEqual(result["losses_flagged"], 1)
        self.assertEqual(result["gains"], 1)
        for invalid in ([1], [1, 2, 3], [1, 2, -1]):
            with self.assertRaises(ValueError):
                metrics(x, actual, d, invalid)


if __name__ == "__main__":
    unittest.main()
