"""Numerical planner and differentiable sequence checks in the MLX environment."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from slie_cpp.internal_debug import fit
from slie_cpp.planner import UpdatePlan


def profile(n):
    return SimpleNamespace(
        shapes={"w": (1, n)}, importance=lambda name, r, c: np.ones(len(c))
    )


class MinimumChange(unittest.TestCase):
    def setUp(self):
        self.p = UpdatePlan(profile(1), {"w": [0]})

    def test_aligned(self):
        J = [[1], [1]]
        np.testing.assert_allclose(self.p.step(J, [1.5, 0]), [0.75])
        d, _ = self.p.minimum_change(J, [1.5, 0], [0], 3)
        np.testing.assert_allclose(d, [1.5])

    def test_slack_and_total_edit(self):
        d, _ = self.p.minimum_change([[1], [-1]], [-0.5, -1], [2], 3)
        np.testing.assert_allclose(d, [-0.5])
        d, _ = self.p.minimum_change([[1], [-1]], [1, -2], [0], 2)
        np.testing.assert_allclose(d, [1])

    def test_equalities(self):
        plan = UpdatePlan(profile(2), {"w": [0, 1]})
        d, _ = plan.minimum_change([[1, 1], [1, -1]], [1, -0.2], [0, 0], 2, 1)
        np.testing.assert_allclose(d, [0.4, 0.6])

    def test_rejections(self):
        for J, b in [([[0]], [1]), ([[1], [-1]], [1, 0]), ([[1]], [2])]:
            with self.assertRaises(ArithmeticError):
                self.p.minimum_change(J, b, [0], 2)
        for radius in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.p.minimum_change([[1]], [1], [0], radius)

    def test_differentiated_fit(self):
        net = SimpleNamespace(
            w={"w": mx.zeros((1, 1))}, margin=lambda w, row: w["w"][0, 0] * row["sign"]
        )
        for sign in (1, -1):
            rows = [dict(repair=True, sign=1), dict(repair=False, sign=sign)]
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                if sign == 1:
                    fit(net, rows, {"w": [0]}, root, profile=profile(1), edit_radius=3)
                    np.testing.assert_allclose(
                        np.fromfile(root / "edits/w.bin", dtype=np.float32), [1.5]
                    )
                else:
                    with self.assertRaises(ArithmeticError):
                        fit(
                            net,
                            rows,
                            {"w": [0]},
                            root,
                            profile=profile(1),
                            edit_radius=3,
                        )
                    self.assertFalse((root / "edits").exists())
                self.assertEqual(net.w["w"].item(), 0)

    def test_nonlinear_step(self):
        def margin(w, row):
            x = w["w"][0, 0]
            return x + 4 * x**2 - 4 * x**3 if row["repair"] else x

        net = SimpleNamespace(w={"w": mx.zeros((1, 1))}, margin=margin)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Full step worsens loss, half reaches a positive margin above one.
            fit(
                net,
                [dict(repair=True), dict(repair=False)],
                {"w": [0]},
                root,
                profile=profile(1),
                edit_radius=3,
            )
            h = json.loads((root / "fit.json").read_text())["history"]
            self.assertEqual(h[0]["fraction"], 0.5)
            rejected, accepted = h[0]["probes"]
            self.assertGreater(rejected["loss"], h[0]["loss"])
            self.assertEqual(accepted["loss"], h[1]["loss"])
            self.assertTrue(all(a["loss"] > b["loss"] for a, b in zip(h, h[1:])))

    def test_competing_targets_cancel_common_direction(self):
        from slie_cpp.internal_debug import rank

        class Tiny:
            candidates = {"w": mx.zeros((1, 2))}
            families = {"w": "linear"}

            def logits(self, w, x):
                a, b = w.get("w", self.candidates["w"])[0]
                return mx.stack([10 * a + x[0] * b, 10 * a - x[0] * b, 1 + a * 0])

            def margin(self, w, row):
                return self.logits(w, row["x"])[row["target"]]

        rows = [
            dict(x=[1], target=0, repair=True),
            dict(x=[-1], target=1, repair=True),
            dict(x=[0], target=2, repair=False),
        ]
        for compare, expected in [(False, 0), (True, 1)]:
            masks, _ = rank(
                Tiny(), rows, budget=1, selection_groups=[[0, 1]] if compare else None
            )
            self.assertEqual(masks["w"].tolist(), [expected])
        with self.assertRaises(ValueError):
            rank(Tiny(), rows[1:], budget=1, selection_groups=[[0, 1]])

    def test_new_rival_at_answer_and_stop(self):
        from slie_cpp.internal_debug import Decoder

        class Tiny:
            w = {"w": mx.zeros((1, 4))}
            margin = Decoder.margin

            def logits(self, w, x):
                a, b, c, d = w["w"][0]
                if x == [3]:
                    return mx.stack([a, 1 + a * 0, 2 * a - b, a * 0 - 4])
                if x == [3, 0]:
                    return mx.stack([1 + c * 0, c, 2 * c - d, c * 0 - 4])
                return mx.stack([a * 0, b * 0, c * 0, 2 + d * 0])

        rows = [
            dict(x=[3], target=0, repair=True),
            dict(x=[3, 0], target=1, repair=True),
            dict(x=[1], target=3, winner=3, repair=False),
        ]
        net = Tiny()
        for enabled in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fit(
                    net,
                    rows,
                    {"w": [0, 1, 2, 3]},
                    root,
                    profile=profile(4),
                    edit_radius=12,
                    challengers=enabled,
                )
                h = json.loads((root / "fit.json").read_text())["history"]
                edit = np.fromfile(root / "edits/w.bin", dtype=np.float32)
                w = {"w": mx.array(edit[None, :])}
                winners = [int(mx.argmax(net.logits(w, r["x"])).item()) for r in rows]
                if enabled:
                    self.assertEqual(winners, [0, 1, 3])
                    self.assertEqual(h[0]["projection"]["challengers"], [2])
                    np.testing.assert_allclose(edit, [2.5, 4, 2.5, 4], atol=1e-5)
                else:
                    self.assertNotEqual(winners[:2], [0, 1])
                self.assertEqual(winners[2], 3)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ArithmeticError, "radius"):
                fit(
                    net,
                    rows,
                    {"w": [0, 1, 2, 3]},
                    Path(tmp),
                    profile=profile(4),
                    edit_radius=6,
                    challengers=True,
                )
            self.assertFalse((Path(tmp) / "edits").exists())

    def test_preview_separates_guard_damage_from_aggregate_loss(self):
        from slie_cpp.internal_debug import Decoder

        class Tiny:
            w = {"w": mx.zeros((1, 1))}
            margin = Decoder.margin

            def logits(self, w, tokens):
                x = w["w"][0, 0]
                target = x - 0.1 if tokens == [1] else 2.0 + x - x * x
                return mx.stack([target, 0 * x])

        rows = [
            dict(x=[1], target=0, repair=True),
            dict(x=[2], target=0, repair=False, guard="confidence"),
        ]
        net = Tiny()
        preview = fit(net, rows, {"w": [0]}, None, profile=profile(1), edit_radius=3)
        step = preview["step"]
        self.assertEqual(step["fraction"], 0.5)
        full, half = step["probes"]
        self.assertLess(full["loss"], step["loss"])
        self.assertFalse(full["protection"]["confidence"]["passed"])
        self.assertTrue(half["protection"]["confidence"]["passed"])
        self.assertAlmostEqual(preview["full"]["w"].item(), 1.6, places=5)
        self.assertAlmostEqual(preview["accepted"]["w"].item(), 0.8, places=5)
        self.assertEqual(net.w["w"].item(), 0.0)

    def test_group_specific_protection(self):
        from slie_cpp.planner import protection_check

        rows = [dict(guard=k, target=0) for k in ("profile", "confidence")]
        for changed, winning in (([2.5, 1.99], 0), ([2.5, 3.0], 1)):
            votes = protection_check(
                rows, [2.0, 2.0], [2.0, 2.35], changed, {0: 0, 1: winning}
            )
            self.assertTrue(votes["profile"]["passed"])
            self.assertFalse(votes["confidence"]["passed"])
