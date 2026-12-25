"""Differentiable joint fitter regressions. Run in the MLX test environment."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from slie_cpp.internal_debug import Decoder, fit


class CompetingTokens:
    w = {"w": mx.zeros((1, 1))}
    margin = Decoder.margin

    def logits(self, weights, tokens):
        x = weights["w"][0, 0]
        if tokens == [1]:
            return mx.stack([x - 0.1, 0 * x])
        # The alternatives redistribute a fixed total probability mass.
        shift = 0.2 * x * x
        return mx.stack([0 * x, mx.log(0.75 + shift), mx.log(0.75 - shift)])


class StepSelection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.net = CompetingTokens()
        self.rows = [dict(x=[1], target=0, repair=True),
                     dict(x=[2], target=0, repair=False, guard="profile")]

    def test_fixed_confidence_can_hide_a_lost_winner(self):
        with self.assertRaisesRegex(RuntimeError, "no improving update"):
            fit(self.net, self.rows, {"w": [0]}, self.root)
        self.assertFalse((self.root/"edits").exists())
        history = json.loads((self.root/"fit_rejected.json").read_text())["history"]
        self.assertLess(history[1]["loss"], history[0]["loss"])
        self.assertEqual(history[1]["protection"]["profile"]["lost"], 1)
        self.assertFalse(history[1]["eligible"])

    def test_backtrack_keeps_the_repair_and_original_winner(self):
        self.rows[1]["guard"] = "behavior"
        fit(self.net, self.rows, {"w": [0]}, self.root, line_search=True)
        value, = np.fromfile(self.root/"edits/w.bin", dtype=np.float32)
        for row in self.rows:
            z = self.net.logits({"w": mx.array([[float(value)]])}, row["x"])
            self.assertEqual(int(mx.argmax(z).item()), row["target"])
        report = json.loads((self.root/"fit.json").read_text())
        self.assertEqual(report["history"][0]["fraction"], 0.5)
        self.assertTrue(report["history"][report["best_step"]]["eligible"])

    def test_a_later_cheaper_step_cannot_replace_an_eligible_edit(self):
        self.rows[1] = dict(x=[2], target=0, repair=False, winner=0)
        with patch("slie_cpp.internal_debug.projected_step",
                   side_effect=[np.array([x]) for x in [0.8, 0.8] + [0.0]*7]):
            fit(self.net, self.rows, {"w": [0]}, self.root)
        report = json.loads((self.root/"fit.json").read_text())
        self.assertEqual(report["best_step"], 1)
        self.assertLess(report["history"][2]["loss"], report["best"])
        self.assertEqual(report["history"][2]["protection"]["winner"]["lost"], 1)
        self.assertAlmostEqual(float(np.fromfile(self.root/"edits/w.bin", dtype=np.float32)[0]), 0.8)
