"""Decision and isolation regressions. No checkpoint required."""

import unittest

try:
    import mlx.core as mx
    import numpy as np
except ImportError:
    mx = None

if mx is not None:
    from slie_cpp.causal_state import Site, initialize, scan

    from experiments.state_forecast import (
        ARMS,
        SKILLS,
        cases,
        decide,
        direction,
        margin,
    )


@unittest.skipIf(mx is None, "requires MLX")
class StateForecastTests(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "panels": [
                {"prompts": [(k + i * 8,) for k in range(8)], "answers": [8, 9]}
                for i in range(2)
            ],
            "guard_ids": [(k,) for k in range(16, 28)],
        }
        self.rows = [
            {
                "skill": skill,
                "arm": arm,
                "kind": kind,
                "mode": mode,
                "case": j,
                "delta": 0.5 if arm == "reset" else 1.0,
                "changed": False,
            }
            for i, skill in enumerate(SKILLS)
            for arm in ARMS
            for j, (kind, mode, _, _) in enumerate(cases(self.spec, i))
        ]

    def test_policy(self):
        self.assertTrue(decide(self.rows)["passed"])
        for patch in ({"delta": 0.5}, {"delta": -0.1}):
            self.assertFalse(
                decide([{**self.rows[0], **patch}, *self.rows[1:]])["passed"]
            )
        for kind in ("guard", "prior"):
            row = next(r for r in self.rows if r["kind"] == kind and r["mode"] == 1)
            row["changed"] = True
            self.assertFalse(decide(self.rows)["passed"])
            row["changed"] = False
        for bad in (
            self.rows[:-1],
            self.rows + [self.rows[0]],
            [{**self.rows[0], "delta": float("nan")}, *self.rows[1:]],
        ):
            with self.assertRaises(ValueError):
                decide(bad)

    def test_direction_uses_direct_only(self):
        seen = []

        class Decoder:
            def logits(self, changes, ids, observe=None, _projection_offsets=None):
                seen.append(ids[0])
                if observe:
                    observe(type("Source", (), {"name": "x"}), mx.ones((1, 1, 3)))
                    return mx.zeros((10,))
                offset = _projection_offsets["y"][0, 0, 0]
                return mx.arange(10) * offset

        site = Site("x", "y", 3, 2)
        for reset in (True, False):
            seen.clear()
            direction(
                Decoder(), site, initialize(site, 1), self.spec["panels"][0], reset
            )
            self.assertEqual(set(seen), set(range(4)))

    def test_competitor_is_recomputed(self):
        self.assertEqual(margin(np.array([1.0, 2.0, 3.0]), 1)["rival"], 2)
        self.assertEqual(margin(np.array([4.0, 2.0, 3.0]), 1)["margin"], -2)
        with self.assertRaises(ValueError):
            margin(np.array([1.0, np.nan]), 0)

    def test_control_is_independent(self):
        site = Site("x", "y", 3, 2)
        params = initialize(site, 1)
        params["output"] = mx.ones((3, 2))
        inputs = mx.arange(12, dtype=mx.float32).reshape(4, 3) / 10
        expected = mx.concatenate(
            [scan(site, params, inputs[i : i + 1])[0] for i in range(4)]
        )
        actual, _ = scan(site, params, inputs, reset_each=True)
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
        self.assertNotEqual(actual.tolist(), scan(site, params, inputs)[0].tolist())
        with self.assertRaises(ValueError):
            scan(site, params, inputs, mx.zeros((2,)), reset_each=True)
