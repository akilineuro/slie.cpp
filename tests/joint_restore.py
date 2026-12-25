"""Controlled FP32 fixtures for restoring a joint repair after the first trial."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from slie_cpp.internal_debug import Decoder, NoImprovement, fit
from slie_cpp.planner import restore_joint


class CurvedPair:
    margin = Decoder.margin
    w = {"w": mx.zeros((1,2))}

    def __init__(self, curvature=0.2):
        self.curvature = curvature

    def logits(self, weights, tokens):
        x,y = weights.get("w", self.w["w"])[0]
        lead = x - 0.1 - 0.25*x*x
        if tokens == [1]:
            return mx.stack([lead, x*0])
        if tokens == [2]:
            return mx.stack([x*0, lead])
        return mx.stack([1 + y - 0.08*x*x - self.curvature*y*y, x*0])


def trial(model, **options):
    rows = [dict(x=[1], repair=True, target=0), dict(x=[2], repair=True, target=1),
            dict(x=[3], repair=False, guard="profile", target=0)]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        try:
            fit(model, rows, {"w":[0,1]}, root, restore_confidence=True, **options)
        except NoImprovement:
            if (root/"edits").exists():
                raise AssertionError("rejected edit")
            return json.loads((root/"fit_rejected.json").read_bytes()), None
        return (json.loads((root/"fit.json").read_bytes()),
                np.fromfile(root/"edits/w.bin", dtype=np.float32))


class JointRestore(unittest.TestCase):
    def test_only_late_restoration_recovers_both(self):
        with patch("slie_cpp.planner.restore_joint", return_value=None):
            ordinary, no_edit = trial(CurvedPair())
        self.assertIsNone(no_edit)
        model = CurvedPair()
        report, edit = trial(model)
        self.assertEqual(report["best_step"], 3)
        steps = report["history"]
        self.assertEqual(len(steps), 9)
        self.assertEqual([s["margins"] for s in steps[:3]],
                         [s["margins"] for s in ordinary["history"][:3]])
        self.assertEqual(sum("joint_restoration" in s for s in steps),1)
        forecast = steps[2]["joint_restoration"]
        self.assertTrue(forecast["applied"])
        self.assertGreater(forecast["predicted_min_repair"],0)
        self.assertGreaterEqual(forecast["predicted_min_clearance"],0)
        self.assertLessEqual(forecast["change_fraction"],.25)
        self.assertLessEqual(forecast["norm_ratio"],1)
        self.assertEqual(steps[3]["joint_check"],dict(repairs_kept=True,floors_kept=True))
        self.assertTrue(steps[3]["eligible"])
        weights = {"w":mx.array(edit[None])}
        self.assertEqual([int(mx.argmax(model.logits(weights,[i])).item()) for i in (1,2,3)], [0,1,0])
        self.assertGreaterEqual(model.logits(weights,[3])[0].item(),1)

    def test_wrong_nonlinear_forecast_discards_step_and_resumes(self):
        with patch("slie_cpp.planner.restore_joint",return_value=None):
            ordinary,_ = trial(CurvedPair(.6))
        report,edit = trial(CurvedPair(.6))
        self.assertIsNone(edit)
        steps = report["history"]
        self.assertGreater(steps[2]["joint_restoration"]["predicted_min_clearance"],0)
        self.assertFalse(steps[3]["joint_check"]["floors_kept"])
        self.assertFalse(steps[3]["eligible"])
        self.assertEqual(steps[4]["margins"],ordinary["history"][3]["margins"])

    def test_guard_recovery_cannot_hide_repair_reversal(self):
        with patch("slie_cpp.planner.restore_joint",return_value=(np.array([0.,.1]),{})):
            report,edit = trial(CurvedPair())
        self.assertIsNone(edit)
        step = report["history"][3]
        self.assertTrue(step["protection"]["profile"]["passed"])
        self.assertEqual(step["joint_check"],dict(repairs_kept=False,floors_kept=True))
        self.assertFalse(step["eligible"])

    def test_native_and_planning_vetoes(self):
        rows = [dict(x=[1],repair=True,target=0),dict(x=[2],repair=True,target=1),
                dict(x=[3],repair=False,guard="profile",winner=0,target=0)]
        for native, window in ((False,True),(True,False),(True,True)):
            with (patch("slie_cpp.projection_preview.evaluate",
                        return_value=dict(feasible=native,protected=True)),
                  patch("slie_cpp.projection_preview.encode",return_value="payload"),
                  patch("slie_cpp.window_preview.evaluate",side_effect=lambda m,b,w,p:
                        dict(passed=p is None or window,binding="stable"))):
                report = fit(CurvedPair(), rows, {"w":[0,1]}, None, restore_confidence=True,
                             native_gaps={},native_source=("model","build"),
                             planning_windows={},complete_preview=True)
            self.assertTrue(report["history"][3]["eligible"])
            self.assertEqual(report["history"][3]["selectable"],native and window)
            self.assertEqual(report["best_step"],3 if native and window else 0)
            self.assertEqual(report["feasible"],native and window)

    def test_distinct_repair_directions(self):
        class Split(CurvedPair):
            w = {"w":mx.zeros((1,3))}

            def logits(self, weights, tokens):
                x,y,z = weights.get("w", self.w["w"])[0]
                first = x - .1 - .25*x*x
                second = z - .1 - .25*z*z
                if tokens == [1]:
                    return mx.stack([first,0*x])
                if tokens == [2]:
                    return mx.stack([0*x,second])
                return mx.stack([1+y-.04*(x*x+z*z)-.2*y*y,0*x])

        model = Split()
        rows = [dict(x=[1],repair=True,target=0),dict(x=[2],repair=True,target=1),
                dict(x=[3],repair=False,guard="profile",target=0)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit(model,rows,{"w":[0,1,2]},root,restore_confidence=True)
            report = json.loads((root/"fit.json").read_bytes())
            step = report["history"][report["best_step"]]
            self.assertEqual(step["joint_check"],dict(repairs_kept=True,floors_kept=True))
            self.assertGreater(min(step["margins"][:2]),0)
            self.assertGreaterEqual(step["margins"][2],1)

    def test_rival_comparisons_and_joint_recovery(self):
        class FourTokens(CurvedPair):
            def logits(self, weights, tokens):
                return mx.concatenate([super().logits(weights,tokens),mx.array([-12.,-13.])])
        report, edit = trial(FourTokens(), protect_rivals=True)
        self.assertIsNotNone(edit)
        self.assertEqual(report["best_step"], 3)
        self.assertEqual(report["history"][3]["competitor_rms"],0.)
        # A protected relative preference can rule out the only corrective move.
        self.assertIsNone(restore_joint([1,0],[[1,0],[0,1],[0,1]],
                                        [-.1,1],[.1,.99],[True,False]))

    def test_weighted_limits_and_conflicts(self):
        plan = SimpleNamespace(scale=np.array([.8,.1]))
        edit, info = restore_joint([1,0],np.eye(2),[-.1,1],[.1,.99],[True,False],plan)
        self.assertGreater(edit[1],.01)
        self.assertLessEqual(np.linalg.norm(edit/plan.scale),1.25)
        self.assertLessEqual(info["change_fraction"],.25)
        # A flat gradient, a conflict or insufficient radius cannot justify a correction.
        for matrix in ([[1,0],[0,0]], [[1,0],[-1,0]], [[1,0],[0,.001]]):
            self.assertIsNone(restore_joint([1,0],matrix,[0,1],[.001,.99],[True,False]))
        self.assertIsNone(restore_joint([1,0],np.eye(2),[0,1],[0,.99],[True,False]))
        with self.assertRaises(ValueError):
            restore_joint([1,0],np.eye(2),[0,1],[np.nan,.99],[True,False])
