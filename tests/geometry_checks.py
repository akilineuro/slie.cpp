import unittest
import numpy as np
import mlx.core as mx
from slie_cpp.gradient_geometry import gather, cosine, difference, dot_by_matrix


class Geometry(unittest.TestCase):
    def test_different_lengths(self):
        rng = np.random.default_rng(127)

        def parts(n):
            return {
                k: (
                    mx.array(rng.normal(size=(n, m)).astype("f")),
                    mx.array(rng.normal(size=(n, 5)).astype("f")),
                )
                for k, m in (("u", 4), ("v", 9))
            }

        def dense(p):
            return [np.asarray(y).T @ np.asarray(x) for x, y in p.values()]

        a, b = parts(7), parts(4)
        expected = [x - y for x, y in zip(dense(a), dense(b))]
        diff = difference(a, b)
        np.testing.assert_allclose(
            dot_by_matrix(diff, b),
            [np.sum(x * y) for x, y in zip(expected, dense(b))],
            atol=0.0001,
        )
        np.testing.assert_allclose(
            gather(diff, {"u": [1, 7], "v": [22]}),
            [expected[0].flat[1], expected[0].flat[7], expected[1].flat[22]],
            atol=1e-5,
        )
        for mask in ([], [1, 1], [-1], [20], [True]):
            with self.assertRaises(ValueError):
                gather(a, {"u": mask})

    def test_invalid_cosine(self):
        for triple in [(0, 0, 1), (1, 3, 1), (1, np.nan, 1)]:
            with self.assertRaises((ValueError, ArithmeticError)):
                cosine(*triple)

    def test_control_subtraction(self):
        from slie_cpp.gradient_geometry import directions

        a = np.array([2.0, 3.0, 4.0])
        b = np.array([2.0, 3.0, 0.0])
        probes = directions(a, b)
        self.assertAlmostEqual(probes["direct"] @ a, 1)
        self.assertAlmostEqual(probes["projected"] @ a, 1)
        self.assertAlmostEqual(probes["projected"] @ b, 0)
        for control in (a, -a, [0.0, 0.0, 0.0], [1.0, 2.0], [1.0, 2.0, np.nan]):
            with self.assertRaises(ValueError):
                directions(a, control)

    def test_factored_optimizer_selection(self):
        from types import SimpleNamespace
        from slie_cpp.gradient_geometry import margin_factors, factors
        from slie_cpp.internal_debug import Decoder, rank
        from experiments.replay_pressure import select

        class Tiny:
            context = 4
            margin = Decoder.margin
            w = {"token_embd.weight": mx.array([[1., 2.], [3., -1.], [-1., 0.5]])}
            candidates = {"w": mx.array([[0.2, 0.1], [0.5, -0.4], [-0.3, 0.2]])}
            families = {"w": "test"}
            graph = SimpleNamespace(nodes=(SimpleNamespace(
                family="test", inputs=("x",), tensors=("w",), width=3),))

            def logits(self, changes, tokens, observe=None, *, _projection_offsets=None):
                x = self.w["token_embd.weight"][mx.array([tokens])]
                if observe:
                    observe(SimpleNamespace(name="x"), x)
                z = x @ changes.get("w", self.candidates["w"]).T
                if _projection_offsets is not None:
                    z = z + _projection_offsets["w"]
                return mx.sum(z[0], axis=0)

        rows = [
            dict(x=[0, 1], target=2, repair=True),
            dict(x=[1], target=1, repair=False, guard="confidence"),
            dict(x=[2], target=2, repair=False, guard="profile"),
        ]
        net = Tiny()
        with mx.stream(mx.cpu):
            parts = [margin_factors(net, r) for r in rows]
            for row, part in zip(rows, parts, strict=True):
                g = mx.grad(lambda w: net.margin(w, row))(net.candidates)
                x, dy = part["w"]
                np.testing.assert_allclose(np.asarray(dy.T @ x), np.asarray(g["w"]), atol=1e-6)
            masks = select(parts, net.families, 2)
            for label, n in (("control_only", 2), ("mean", 3)):
                reference, _ = rank(net, rows[:n], budget=2)
                np.testing.assert_array_equal(masks[label]["w"], reference["w"])
            x, dy = factors(net, [0, 1], 2, 1, verify_logits=True)["w"]
            np.testing.assert_allclose(np.asarray(dy.T @ x), [[0, 0], [-4, -1], [4, 1]])
