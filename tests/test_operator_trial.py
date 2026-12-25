import copy
import math
import unittest

from experiments.operator_trial import SPLITS, REPLAY, CONFIRM, gate, verify


class OperatorTrial(unittest.TestCase):
    def setUp(self):
        def row(case, old):
            return dict(case=case.name,
                        base=dict(prediction=case.target if old else "", ok=old, nll=1.0),
                        candidate=dict(prediction=case.target, ok=True, nll=0.5))
        self.records = {k: [row(c, k == "retention") for c in cases]
                        for k, cases in SPLITS.items()}

    def test_independent_checks(self):
        cases = [c for group in SPLITS.values() for c in group] + REPLAY
        cases += CONFIRM["held_out"] + CONFIRM["retention"]
        self.assertEqual(len(set(c.prefix for c in cases)), len(cases))
        for case in cases:
            for value in ["+", "-", "^", "*", "|", "&", "", " **", " ^ b", "\n+", "print(9)"]:
                self.assertEqual(verify(case, value), case.target == value)

    def test_positive(self):
        summary, reasons = gate(self.records)
        self.assertFalse(reasons)
        self.assertEqual(summary["held_out"]["wins"], len(SPLITS["held_out"]))

    def test_overfit(self):
        for row in self.records["held_out"]:
            row["candidate"] = row["base"]
        self.assertIn("insufficient held-out first-pass gain", gate(self.records)[1])

    def test_reject_regression_despite_improvement(self):
        m = self.records["retention"][0]["candidate"]
        m.update(prediction="^", ok=False)
        self.assertIn("lost a previously correct retention case", gate(self.records)[1])
        m.update(prediction="+", ok=True, nll=10.0)
        self.assertIn("retention likelihood regression", gate(self.records)[1])

    def test_missing_tampered_and_nonfinite(self):
        for change in (lambda r: r.pop("train"), lambda r: r["held_out"].pop(),
                       lambda r: r["train"].append(r["train"][0]),
                       lambda r: r["train"][0].pop("base"),
                       lambda r: r["train"][0]["base"].update(prediction="^"),
                       lambda r: r["retention"][0]["base"].update(nll=math.nan),
                       lambda r: r["held_out"][0]["candidate"].update(nll=math.inf)):
            records = copy.deepcopy(self.records)
            change(records)
            self.assertTrue(gate(records)[1])
