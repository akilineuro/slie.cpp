"""Measured confidence loss on a nonlinear MLX graph, with a conflicting control."""
import json
from pathlib import Path
import tempfile
import unittest

import mlx.core as mx
import numpy as np

from slie_cpp.internal_debug import Decoder, NoImprovement, fit


class Curved:
    w = {"w": mx.zeros((1, 2))}
    margin = Decoder.margin

    def logits(self, weights, tokens):
        x, y = weights.get("w", self.w["w"])[0]
        score = x - 0.1 - 0.25*x*x if tokens == [1] else 1.0 + y - 0.08*x*x
        return mx.stack([score, x*0])


class GuardRestore(unittest.TestCase):
    rows = [dict(x=[1], repair=True, target=0),
            dict(x=[2], repair=False, target=0, guard="profile")]

    def run_fit(self, columns, **kwargs):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        try:
            fit(Curved(), self.rows, {"w": columns}, root, **kwargs)
        except NoImprovement:
            self.assertFalse((root/"edits").exists())
            return json.loads((root/"fit_rejected.json").read_text()), None
        return (json.loads((root/"fit.json").read_text()),
                np.fromfile(root/"edits/w.bin", dtype=np.float32))

    def test_parent_linearization_misses_confidence_loss(self):
        report, edit = self.run_fit([0, 1])
        self.assertIsNone(edit)
        first = report["history"][1]
        self.assertEqual(first["protection"]["profile"]["lost"], 0)
        self.assertAlmostEqual(first["protection"]["profile"]["extra_shortfall"], 0.2048, places=5)
        self.assertFalse(first["eligible"])

    def test_restore(self):
        report, edit = self.run_fit([0, 1], restore_confidence=True)
        self.assertIsNotNone(edit)
        probe = report["history"][1]["restoration"]
        self.assertAlmostEqual(probe["predicted_shortfall"], 0)
        self.assertTrue(probe["applied"])
        self.assertLessEqual(probe["change_fraction"], 0.25)
        self.assertLessEqual(probe["norm_ratio"], 1)
        restored = report["history"][2]
        self.assertTrue(restored["eligible"])
        self.assertGreater(restored["margins"][0], 0)
        self.assertGreaterEqual(restored["margins"][1], 1)
        for row in self.rows:
            z = Curved().logits({"w": mx.array(edit[None])}, row["x"])
            self.assertEqual(mx.argmax(z).item(), 0)
            if not row["repair"]:
                self.assertGreaterEqual(z[0].item(), 1)

    def test_only_shared_coordinate_cannot_restore(self):
        report, edit = self.run_fit([0], restore_confidence=True)
        self.assertIsNone(edit)
        self.assertEqual(report["best_step"], 0)

    def test_weighted_radius_and_limited_motion(self):
        from types import SimpleNamespace
        from slie_cpp.planner import restore_step

        plan = SimpleNamespace(scale=np.array([0.8, 0.1]))
        delta = np.array([1.0, 0.0])
        base = np.array([0., 1.])
        mask = np.array([False, True])
        for loss in (0.0001, 0.1, 1.0):
            actual = base - [0., loss]
            trial = restore_step(delta, [[1,0],[0,1],[0,0]], base, actual, mask, plan)
            self.assertIsNotNone(trial)
            self.assertGreater(trial[1], 0)
            radius = np.linalg.norm(delta / plan.scale)
            self.assertLessEqual(np.linalg.norm(trial / plan.scale), radius)
            self.assertLessEqual(np.linalg.norm((trial - delta) / plan.scale), radius / 4)
        self.assertIsNone(restore_step(delta, np.zeros((2,2)), base, actual, mask))
        self.assertIsNone(restore_step(delta, np.eye(2), base, base, mask))
        with self.assertRaises(ValueError):
            restore_step(delta, np.eye(2), [0, np.nan], actual, mask)

    def test_invalid_combinations(self):
        for value in (1, "yes", None):
            with self.assertRaisesRegex(ValueError, "restoration"):
                self.run_fit([0,1], restore_confidence=value)
        with self.assertRaisesRegex(ValueError, "restoration"):
            self.run_fit([0,1], restore_confidence=True, line_search=True)
