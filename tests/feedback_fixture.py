"""An initially distant rival accelerates after a weight change."""
import unittest

import mlx.core as mx

from joint_restore import trial
from lead_fixture import Crossing


class Accelerating(Crossing):
    def __init__(self, lower=2.15, upper=2.85, acceleration=5., curvature=.02):
        super().__init__(lower,upper,curvature)
        self.acceleration = acceleration

    def logits(self, weights, tokens):
        z = super().logits(weights,tokens)
        if tokens != [1]:
            return z
        x = weights.get("w",self.w["w"])[0,0]
        return z.at[3].add(self.acceleration * mx.maximum(0.,x-2)**2)


class FeedbackFixture(unittest.TestCase):
    def test_recovers_after_misleading_local_derivative(self):
        report, edit = trial(Accelerating())
        steps = report["history"]
        self.assertTrue(steps[2]["lead_balance"]["applied"])
        self.assertLess(steps[3]["margins"][0], 0)
        self.assertGreater(min(steps[4]["margins"][:2]), 0)
        self.assertIsNotNone(edit)
        from slie_cpp.recovery_evidence import feedback_counts
        counts = feedback_counts(steps, [dict(repair=r) for r in (True,True,False)])
        self.assertEqual(counts, dict(checked=1,adjusted=1,joint=1))

    def test_adjustment_uses_one_slot_and_respects_vetoes(self):
        from unittest.mock import patch
        from slie_cpp.internal_debug import fit
        rows = [dict(x=[1],repair=True,target=0),dict(x=[2],repair=True,target=1),
                dict(x=[3],repair=False,target=0,winner=0,guard="profile")]
        for native, window in ((False,True),(True,False),(True,True)):
            with (patch("slie_cpp.projection_preview.evaluate",
                        return_value=dict(feasible=native, protected=True)) as check,
                  patch("slie_cpp.projection_preview.encode", return_value="delta"),
                  patch("slie_cpp.window_preview.evaluate",side_effect=lambda m,b,w,p:
                        dict(passed=p is None or window, binding="fixed"))):
                result = fit(Accelerating(),rows,{"w":[0,1]},None,complete_preview=True,
                             restore_confidence=True,native_gaps={},native_source=("m","b"),
                             planning_windows={})
            self.assertTrue(result["history"][3]["feedback"]["applied"])
            self.assertTrue(check.called)
            self.assertLessEqual(len(result["history"]),9)
            self.assertEqual(result["feasible"],native and window)

    def test_impossible_pair_remains_rejected(self):
        report, edit = trial(Accelerating(lower=2.31,upper=2.65,acceleration=12.))
        self.assertIsNone(edit)
        self.assertLessEqual(len(report["history"]),9)
        self.assertFalse(any(s.get("feedback",{}).get("applied") for s in report["history"]))

    def test_rejected_attempt_reports_counts_without_logits(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from slie_cpp.step_rejection import diagnostic
        rows = [dict(repair=r) for r in (True,True,False)]
        report, edit = trial(Accelerating(lower=2.31,upper=2.65,acceleration=12.))
        self.assertIsNone(edit)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"report.json"
            report["history"][3]["feedback"]["private"] = "marker"
            p.write_text(json.dumps(report))
            summary = diagnostic(p,rows,restore_confidence=True)
            self.assertGreater(summary["feedback"]["checked"],0)
            self.assertEqual(summary["feedback"]["adjusted"],0)
            self.assertNotIn("marker",json.dumps(summary))
            report["history"][3]["feedback"]["applied"] = True
            p.write_text(json.dumps(report))
            self.assertIsNone(diagnostic(p,rows,restore_confidence=True))
