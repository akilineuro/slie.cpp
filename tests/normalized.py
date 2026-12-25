"""Numerical regression for finite-step residual forecasts."""

from types import SimpleNamespace
import unittest
import mlx.core as mx
import numpy as np
from slie_cpp.internal_debug import Decoder, fit
from slie_cpp.directions import EditSpace
from slie_cpp.derivative_check import audit, objective
from slie_cpp.residual_forecast import repair_plane, residual_tangent, forecast
from slie_cpp.graph import Operation


class Tiny:
    eps = 0.01
    margin = Decoder.margin

    def __init__(self):
        self.w = {
            "w": mx.zeros((1, 2)),
            "norm": mx.ones(2),
            "output": mx.array([[0.0, 2.0], [0.0, 0.0], [0.0, -1.0]]),
        }
        self.candidates = {"w": self.w["w"]}
        self.graph = SimpleNamespace(
            nodes=[
                Operation("r", "add", (), (), 2),
                Operation("n", "rms", ("r",), ("norm",), 2),
                Operation("logits", "last_linear", ("n",), ("output",), 3),
            ]
        )

    def logits(self, w, x, observe=None):
        a = w.get("w", self.w["w"])[0, 0]
        r = mx.stack([1.0 + a * 0, a if x == [1] else -1.0 + a * 0])
        if observe:
            observe(self.graph.nodes[0], r[None, None, :])
        return self.w["output"] @ mx.fast.rms_norm(r, self.w["norm"], self.eps)


class Normalization(unittest.TestCase):
    def setUp(self):
        self.net = Tiny()
        self.space = EditSpace(self.net, {"w": [0]})

    def test_fixed_and_guard(self):
        for rival in (1, None):
            report = audit(self.space, [1], 0, rival, [1.0], [1 / 256, 1.0])
            probes = report["paths"]["joint"]["probes"]
            self.assertLess(abs(probes[0]["derivative_error"]), 0.0001)
            self.assertGreater(abs(probes[1]["linear_error"]), 0.1)
        with self.assertRaises(ValueError):
            objective([0, 2], 1, 1)

    def test_supporting_plane(self):
        space = self.space
        base, slope = residual_tangent(space, [1], space.expand([1.0]))
        for trial in (0.1, 0.5, 1.0):
            point = base + trial * slope
            v, b = repair_plane(
                self.net, space.weights, space.indices, [1], point, 0, 1, 1.5
            )
            for x in np.linspace(-2.0, 2.0, 41):
                logits = forecast(self.net, base, slope, float(x))
                gap = objective(logits, 0, 1)
                rms = np.sqrt((1 + x * x) / 2 + self.net.eps)
                self.assertGreaterEqual(x * v[0] - b + 1e-5, (gap - 1.5) * rms)
                if abs(x - trial) < 1e-6:
                    self.assertAlmostEqual(x * v[0] - b, (gap - 1.5) * rms, places=5)

    def test_bounded_preview(self):
        profile = SimpleNamespace(
            shapes={"w": (1, 2)}, importance=lambda *a: np.ones(1)
        )
        rows = [
            dict(x=[1], target=0, repair=True),
            dict(x=[2], winner=2, target=2, repair=False),
        ]

        def trial(normalized, radius=3.0):
            return fit(
                self.net,
                rows,
                {"w": [0]},
                None,
                profile=profile,
                edit_radius=radius,
                normalized=normalized,
            )

        old = trial(False)
        new = trial(True)
        self.assertLess(self.net.margin(old["full"], rows[0]).item(), 1.4)
        self.assertAlmostEqual(
            self.net.margin(new["accepted"], rows[0]).item(), 1.5, places=4
        )
        self.assertTrue(new["step"]["projection"]["normalization_cuts"])
        with self.assertRaises(ArithmeticError):
            trial(True, 0.8)
        self.assertEqual(self.net.w["w"][0, 0].item(), 0.0)

    def test_complete_preview_matches_persisted_sparse_edit(self):
        import tempfile
        from pathlib import Path
        import json

        profile = SimpleNamespace(
            shapes={"w": (1, 2)}, importance=lambda *a: np.ones(1)
        )
        rows = [
            dict(x=[1], target=0, repair=True),
            dict(x=[2], winner=2, target=2, repair=False),
        ]
        for normalized in (False, True):
            opts = dict(profile=profile, edit_radius=3.0, normalized=normalized)
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                with self.assertRaisesRegex(ValueError, "cannot export"):
                    fit(
                        self.net,
                        rows,
                        {"w": [0]},
                        folder,
                        complete_preview=True,
                        **opts,
                    )
                preview = fit(
                    self.net, rows, {"w": [0]}, None, complete_preview=True, **opts
                )
                self.assertFalse(list(folder.iterdir()))
                fit(self.net, rows, {"w": [0]}, folder, **opts)
                saved = json.loads((folder / "fit.json").read_text())
                self.assertEqual(saved["history"], preview["history"])
                self.assertEqual(saved["best"], preview["best"])
                delta = np.fromfile(folder / "edits/w.bin", dtype=np.float32)
                np.testing.assert_array_equal(
                    np.asarray(preview["final"]["w"]).ravel(), delta
                )
                self.assertEqual(self.net.w["w"][0, 0].item(), 0.0)
