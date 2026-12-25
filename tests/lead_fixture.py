"""Mixed repair leads with changing full-vocabulary competitors."""
import unittest

import mlx.core as mx

from joint_restore import trial
from recovery_step import SwitchingRival


class Crossing(SwitchingRival):
    def __init__(self, lower=2.1, upper=2.45, curvature=.02):
        self.lower, self.upper, self.curvature = lower, upper, curvature

    def logits(self, weights, tokens):
        x, y = weights.get("w", self.w["w"])[0]
        target = x - .5
        if tokens == [1]:
            return mx.stack([target, x*0, target-.1*(x-1.8), target-(self.upper-x)])
        if tokens == [2]:
            return mx.stack([x*0, target, target-.1*(x-self.lower), x*0-1])
        return mx.stack([1+y-.25*y*y-self.curvature*x*x, x*0])


class LeadFixture(unittest.TestCase):
    def test_keep_first_target_against_emerging_competitor(self):
        model = Crossing()
        report, edit = trial(model)
        steps = report["history"]
        self.assertTrue(steps[1]["restoration"]["applied"])
        self.assertGreater(steps[2]["margins"][0], 0)
        self.assertLess(steps[2]["margins"][1], 0)
        self.assertGreater(min(steps[3]["margins"][:2]), 0)
        self.assertIsNotNone(edit)
        self.assertLessEqual(len(steps), 9)
        weights = {"w":mx.array(edit[None])}
        self.assertEqual([int(mx.argmax(model.logits(weights,[i])).item())
                          for i in (1,2,3)], [0,1,0])
        self.assertTrue(all(min(s["margins"][:2]) > 0 for s in steps[3:]))
        self.assertEqual(steps[2]["lead_balance"]["threatened"], 1)
        self.assertTrue(steps[report["best_step"]]["eligible"])
        from slie_cpp.recovery_evidence import recovery_summary
        evidence = recovery_summary(steps,[dict(repair=v) for v in (True,True,False)])
        self.assertIn(3,evidence["joint_after_balance"])
        self.assertNotIn(4,evidence["balanced"])
        steps[2]["lead_balance"]["fraction"] = 1.
        with self.assertRaises(ValueError):
            recovery_summary(steps,[dict(repair=v) for v in (True,True,False)])

    def test_vetoes_and_fixed_budget(self):
        from unittest.mock import patch
        from slie_cpp.internal_debug import fit
        rows = [dict(x=[1],repair=True,target=0),dict(x=[2],repair=True,target=1),
                dict(x=[3],repair=False,target=0,winner=0,guard="profile")]
        for native, window in ((False,True),(True,False),(True,True)):
            with (patch("slie_cpp.projection_preview.evaluate",
                        return_value=dict(feasible=native,protected=True)) as check,
                  patch("slie_cpp.projection_preview.encode",return_value="delta"),
                  patch("slie_cpp.window_preview.evaluate",side_effect=lambda m,b,w,p:
                        dict(passed=p is None or window,binding="fixed"))):
                result = fit(Crossing(),rows,{"w":[0,1]},None,complete_preview=True,
                             restore_confidence=True, native_gaps={},native_source=("m","b"),
                             planning_windows={})
            self.assertTrue(check.called)
            self.assertLessEqual(len(result["history"]),9)
            self.assertEqual(result["feasible"], native and window)
            self.assertEqual(result["best_step"] > 0, native and window)

    def test_no_joint_interval(self):
        report, edit = trial(Crossing(lower=2.6,upper=2.2))
        self.assertIsNone(edit)
        self.assertEqual(report["history"][2]["lead_balance"],
                         dict(applied=False,reason="disjoint"))
