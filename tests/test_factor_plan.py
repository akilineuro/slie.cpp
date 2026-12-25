"""Check matrix-free joint derivatives against full decoder weight derivatives."""

import unittest
from types import SimpleNamespace

try:
    import numpy as np
except ImportError:
    np = None

from test_factored_rank import decoder, mx


@unittest.skipIf(np is None, "requires NumPy")
class Factors(unittest.TestCase):
    def test_native_veto(self):
        from slie_cpp.factor_plan import native_veto

        miss = (2, 1.0, -2.0)
        win = (1, 2.0, 1.0)
        rows = [
            (role, prefix, 1, win if role == "guards" else miss, win)
            for role in ("direct", "transfer", "guards")
            for prefix in (False, True)
        ]
        self.assertEqual(native_veto(rows), [])
        rows[0] = ("direct", False, 1, miss, (3, 4.0, -1.0))
        rows[-1] = ("guards", True, 1, win, (1, 3.0, 0.5))
        reasons = native_veto(rows)
        self.assertIn("no direct gain with prefix=False", reasons)
        self.assertIn("guard drift 5", reasons)
        self.assertIn(
            "lost answer 6", native_veto(rows + [("transfer", False, 1, win, miss)])
        )
        with self.assertRaises(ValueError):
            native_veto(rows[:-1])
        for bad in ((1, 2.0, -1.0), (2, 3.0, 0.0), (1, 1.0, 2.0), (1, 2.0, np.nan)):
            with self.assertRaises(ValueError):
                native_veto(rows + [("direct", True, 1, miss, bad)])

    def test_payload(self):
        from slie_cpp.factor_plan import payload

        layout = SimpleNamespace(
            tensors={k: SimpleNamespace(shape=(2, 3)) for k in ("a", "b")},
            computation_graph=lambda: SimpleNamespace(
                candidates={"a": "attn", "b": "ffn"}
            ),
        )
        x = np.arange(5, dtype="<f4")[None, :]
        edits = {"b": x, "a": x}
        self.assertEqual(
            payload("model", layout, edits, 10),
            b"SLIE_FACTORS_V1 model 2\na 1\n"
            + x.tobytes()
            + b"\nb 1\n"
            + x.tobytes()
            + b"\n",
        )
        for limit in (True, -1, 9, 131073):
            with self.assertRaises(ValueError):
                payload("model", layout, edits, limit)
        for block in [
            x.astype("d"),
            x[:, :4],
            np.full_like(x, np.nan),
            np.tile(x, (3, 1)),
            x[0],
        ]:
            with self.assertRaises(ValueError):
                payload("model", layout, {"b": block}, 32)
        with self.assertRaises(ValueError):
            payload("model", layout, {"other": x}, 10)

    def test_conflicting_constraints(self):
        from slie_cpp.factor_plan import solve

        with self.assertRaisesRegex(ValueError, "incompatible"):
            solve(np.array([[1.0, 2.0], [1.0, 2.0]]), 1)
        jac = np.array([[2.0, 3.0, 4.0], [1.0, 0.0, 1.0]])
        direction = solve(jac, 1)
        self.assertAlmostEqual(np.linalg.norm(direction), 1.0)
        self.assertGreater(jac[0] @ direction, 0)
        self.assertAlmostEqual(jac[1] @ direction, 0)

    @unittest.skipIf(mx is None, "requires MLX")
    def test_factor_forward(self):
        from slie_cpp.factor_plan import factor_logits

        rng = np.random.default_rng(42)
        with mx.stream(mx.cpu):
            for arch in ("llama", "qwen2"):
                net = decoder(arch)
                edits, full = {}, {}
                for key, w in net.candidates.items():
                    rows, width = w.shape
                    block = rng.normal(0, 0.2, (2, rows + width)).astype("<f4")
                    edits[key] = block
                    full[key] = w + mx.array(block[:, width:].T @ block[:, :width])
                tokens = [2, 3, 1]
                np.testing.assert_allclose(
                    factor_logits(net, tokens, edits),
                    net.logits(full, tokens),
                    atol=2e-6,
                )
                for bad in (
                    {},
                    {"unknown": block},
                    {key: block[:, :-1]},
                    {key: block.astype("d")},
                    {key: np.full_like(block, np.nan)},
                ):
                    with self.assertRaises(ValueError):
                        factor_logits(net, tokens, bad)

    @unittest.skipIf(mx is None, "requires MLX")
    def test_dense_oracle(self):
        from slie_cpp.factor_plan import plan

        direct = [([2, 3], 4, 5), ([6, 7], 8, 3)]
        guards = [([3, 4, 1], 7, 2)]
        transfer = [([9, 7, 6], 8, 2)]
        with mx.stream(mx.cpu):
            for arch in ("llama", "qwen2"):
                net = decoder(arch)
                edits, report = plan(
                    net, direct, guards, transfer, budget=58, scale=0.001
                )
                self.assertLessEqual(report["factor_elements"], 58)
                self.assertGreaterEqual(len(edits), 2)
                self.assertLess(abs(report["guards"][0]), 1e-8)
                for role, bank in zip(
                    ("direct", "guards", "transfer"),
                    (direct, guards, transfer),
                    strict=True,
                ):
                    for (tokens, target, rival), pred in zip(
                        bank, report[role], strict=True
                    ):

                        def gap(weights, t=tokens, a=target, b=rival, model=net):
                            z = model.logits(weights, t)
                            return z[a] - z[b]

                        grads = mx.grad(gap)(net.candidates)
                        dense = 0
                        for name, block in edits.items():
                            a, b = np.split(
                                block, [net.candidates[name].shape[1]], axis=1
                            )
                            dense += np.sum(np.asarray(grads[name]) * (b.T @ a))
                        self.assertAlmostEqual(float(dense), pred, delta=2e-8)
                changed, _ = plan(
                    net, direct, guards, [([9, 7, 6], 2, 8)], budget=58, scale=0.001
                )
                for name in edits:
                    np.testing.assert_array_equal(edits[name], changed[name])
                with self.assertRaisesRegex(ValueError, "overlap"):
                    plan(net, direct, guards, direct, budget=58, scale=0.001)
                with self.assertRaisesRegex(ValueError, "no joint"):
                    plan(net, direct, guards, transfer, budget=6, scale=0.001)
