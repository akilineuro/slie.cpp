"""Optional MLX tests. No checkpoint required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np
from slie_cpp.guard_audit import compare
from slie_cpp.internal_debug import (
    Decoder,
    competitor_pairs,
    fit,
    guard_goals,
    log_odds,
    projected_step,
    rank,
    validate,
)


class Fake:
    def __init__(self, index):
        self.index = index
        self.candidates = {
            f"blk.{i}.{part}.weight": mx.zeros((4, 4))
            for i in range(2)
            for part in ("attn_v", "ffn_up")
        }
        self.families = {k: "attn" if ".attn_" in k else "ffn" for k in self.candidates}

    def logits(self, w, tokens):
        return mx.array([1.0, 0.0])

    def margin(self, w, row):
        return (
            sum(
                v.flatten()[self.index] * (10 if k.startswith("blk.1.") else 1)
                for k, v in w.items()
            )
            if row["repair"]
            else sum(v.flatten()[0] for v in w.values())
        )


class Internal(unittest.TestCase):
    def test_behavior_backtracking(self):
        class Tiny:
            margin = Decoder.margin

            def __init__(self):
                self.w = {"m": mx.array([[-0.1, -0.2]])}

            def logits(self, weights, tokens):
                v = weights["m"].flatten()[tokens[0]]
                return mx.stack([v, mx.array(0.0)])

        rows = [
            {"x": [0], "target": 0, "repair": True, "winner": 1},
            {"x": [1], "target": 0, "repair": False, "guard": "behavior", "winner": 1},
        ]
        with TemporaryDirectory() as temp:
            path = Path(temp)
            fit(Tiny(), rows, {"m": [0, 1]}, path, line_search=True)
            delta = np.fromfile(path / "edits" / "m.bin", dtype="<f4")
            self.assertGreater(delta[0], 0.1)
            self.assertGreater(delta[1], 0.2)
            rows[1]["guard"] = "isolate"
            with self.assertRaises(ValueError):
                fit(Tiny(), rows, {"m": [0, 1]}, path, line_search=True)

    def test_confidence(self):
        a = mx.array([101.0, 100.0, 90.0])
        b = mx.array([101.0, 100.0, 99.0])
        self.assertGreater(log_odds(a, 0).item(), log_odds(b, 0).item())
        self.assertAlmostEqual(
            log_odds(b, 0).item(), 1 - np.log1p(np.exp(-1)), places=5
        )
        rows = [{"guard": "behavior"}, {"guard": "confidence"}, {}]
        np.testing.assert_allclose(
            guard_goals(rows, np.array([-1.0, 2.0, 3.0])), [0.15, 2.35, 3.0]
        )

    def test_profile_guard_keeps_initial_confidence(self):
        rows = [{"x":[1],"target":0,"repair":False,"guard":"profile"},
                {"x":[2],"target":1,"repair":True}]
        validate(rows, 5, 8)
        np.testing.assert_array_equal(guard_goals(rows,np.array([-3.5,-1.])),[-3.5,-1.])
        with self.assertRaises(ValueError):
            validate([{**rows[0],"repair":True},rows[1]],5,8)

    def test_competition(self):
        self.assertEqual(
            competitor_pairs(mx.array([1.0, 4.0, 3.0, 7.0, 2.0]), 3), [(1, 2), (1, 4)]
        )
        self.assertEqual(
            competitor_pairs(mx.array([1.0, 4.0, 3.0, 7.0, 2.0]), 0), [(3, 1), (3, 2)]
        )

    def test_audit(self):
        base = [[(2, 2, 0.1), (3, 3, 0.2)]]
        self.assertTrue(compare(base, base)["passed"])
        self.assertFalse(compare(base, [[(2, 2, 0.1), (3, 4, 0.2)]])["passed"])
        self.assertFalse(compare(base, [[(2, 2, 0.2), (3, 3, 0.2)]])["passed"])
        with self.assertRaises(ValueError):
            compare(base, [[(2, 2, 0.1)]])
        with self.assertRaises(ValueError):
            compare([[(2, 1, 0.5)]], [[(2, 2, 0.1)]])

    def test_selection(self):
        for index in [5, 11]:
            m, _ = rank(
                Fake(index), [{"x": [1], "repair": True}, {"x": [2], "repair": False}]
            )
            self.assertEqual(set(m), {"blk.1.attn_v.weight", "blk.1.ffn_up.weight"})
            self.assertTrue(all(index in v for v in m.values()))

    def test_projection(self):
        delta = projected_step([[1, 1, 0], [0, 1, 1]], [1, 0])
        np.testing.assert_allclose(
            [delta[0] + delta[1], delta[1] + delta[2]], [1, 0], atol=1e-8
        )

    def test_decisions(self):
        a = {"x": [1], "target": 2, "repair": True}
        b = {"x": [2], "target": 1, "repair": False}
        validate([a, b], 3, 2)
        for rows in [
            [a],
            [a, dict(b, x=[1])],
            [a, dict(b, target=3)],
            [a, dict(b, x=[-1])],
            [dict(a, guard="behavior"), b],
            [a, dict(b, guard="unknown")],
        ]:
            with self.assertRaises(ValueError):
                validate(rows, 3, 2)


if __name__ == "__main__":
    unittest.main()
