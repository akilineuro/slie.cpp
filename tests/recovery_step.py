"""A changing strongest competitor produces a long least-squares step."""
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from joint_restore import trial
from slie_cpp.internal_debug import Decoder, fit
from slie_cpp.planner import limit_recovery, recovery_radius


class SwitchingRival:
    margin = Decoder.margin
    w = {"w": mx.zeros((1, 2))}

    def __init__(self, saturation=.25):
        self.saturation = saturation

    def logits(self, weights, tokens):
        x, y = weights.get("w", self.w["w"])[0]
        target, rival = x - .5, .9*x - .29
        if tokens == [1]:
            return mx.stack([target, x*0, rival])
        if tokens == [2]:
            return mx.stack([x*0, target, rival])
        return mx.stack([1+y-self.saturation*y*y-.02*x*x, x*0])


class RecoveryStep(unittest.TestCase):
    def test_restored_step_handles_a_new_competitor(self):
        model = SwitchingRival()
        with patch("slie_cpp.planner.limit_recovery",
                   side_effect=lambda direction, *_: (direction, {})):
            original, original_edit = trial(model)
        self.assertIsNone(original_edit)
        self.assertEqual(sum(s["protection"]["profile"]["lost"]
                             for s in original["history"]), 6)
        report, edit = trial(model)
        steps = report["history"]
        self.assertTrue(steps[1]["restoration"]["applied"])
        self.assertLess(max(steps[2]["margins"][:2]), 0)
        self.assertGreater(steps[2]["margins"][2], steps[1]["margins"][2])
        self.assertLessEqual(len(steps), 9)
        self.assertEqual([s["margins"] for s in steps[:3]],
                         [s["margins"] for s in original["history"][:3]])
        self.assertLess(steps[2]["recovery"]["fraction"], 1)
        self.assertTrue(steps[3]["joint_restoration"]["applied"])
        self.assertTrue(steps[4]["joint_check"]["floors_kept"])
        self.assertFalse(any(s["protection"]["profile"]["lost"] for s in steps))
        self.assertIsNotNone(edit)
        selected = steps[report["best_step"]]
        self.assertTrue(selected["eligible"])
        self.assertGreaterEqual(selected["margins"][2], 1)
        weights = {"w": mx.array(edit[None])}
        self.assertEqual([int(mx.argmax(model.logits(weights, [i])).item())
                          for i in (1, 2, 3)], [0, 1, 0])

    def test_unsaturated_guard_and_native_veto(self):
        report, edit = trial(SwitchingRival(0.))
        self.assertIsNotNone(edit)
        self.assertFalse(any(s["protection"]["profile"]["lost"] for s in report["history"]))
        rows = [dict(x=[1], repair=True, target=0), dict(x=[2], repair=True, target=1),
                dict(x=[3], repair=False, guard="profile", target=0, winner=0)]
        for native, window in ((False, True), (True, False), (True, True)):
            with (patch("slie_cpp.projection_preview.evaluate",
                        return_value=dict(feasible=native, protected=True)) as check,
                  patch("slie_cpp.projection_preview.encode", return_value="payload"),
                  patch("slie_cpp.window_preview.evaluate", side_effect=lambda m,b,w,p:
                        dict(passed=p is None or window, binding="constant"))):
                result = fit(SwitchingRival(), rows, {"w":[0,1]}, None,
                             restore_confidence=True, native_gaps={}, complete_preview=True,
                             planning_windows={}, native_source=("model","build"))
            self.assertTrue(check.called)
            self.assertEqual(result["feasible"], native and window)
            self.assertEqual(result["best_step"] > 0, native and window)
            self.assertLessEqual(len(result["history"]), 9)

    def test_weighted_radius_and_forecast_error(self):
        from types import SimpleNamespace
        plan = SimpleNamespace(scale=np.array([1., .1]))
        self.assertEqual(recovery_radius(2, [0], [2], [2]), 2)
        self.assertEqual(recovery_radius(2, [0], [2], [0]), 1)
        self.assertEqual(recovery_radius(2, [0], [0], [0]), 2)
        move, info = limit_recovery([3, .4], 1., plan)
        self.assertAlmostEqual(info["fraction"], .2)
        self.assertAlmostEqual(np.linalg.norm(move/plan.scale), 1.)
        np.testing.assert_array_equal(limit_recovery([0, 0], 1., plan)[0], [0, 0])
        with self.assertRaises(ValueError):
            recovery_radius(2, [0], [np.nan], [0])
        with self.assertRaises(ValueError):
            limit_recovery([1], 1., plan)
        with self.assertRaises(ArithmeticError):
            limit_recovery([np.nan], 1.)
