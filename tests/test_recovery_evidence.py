import json
import unittest

from experiments.joint_worker import examples as prior
from experiments.recovery_worker import examples
from slie_cpp.recovery_evidence import recovery_summary


class RecoveryEvidence(unittest.TestCase):
    def test_unseen_associations(self):
        train, held, guards, retention = examples()
        prompts = [row[-2] for row in train + held + guards + retention]
        self.assertEqual(len(set(prompts)), len(prompts))
        for cpu in (True, False):
            old = {row[-2] for bank in prior(cpu_trial=cpu) for row in bank}
            self.assertFalse(set(prompts) & old)
        self.assertEqual([y for p,y in held[2:4]], [y for p,y in train])
        self.assertIn("get('dune')", held[2][0])
        self.assertIn("['lime']", train[0][0])
        self.assertFalse({y for p,y in train} & {y for p,y in held[4:]})

    def setUp(self):
        self.rows = [dict(repair=True), dict(repair=False)]
        self.steps = [dict(step=i, margins=[-1.,1.], selectable=False,
                           protection={"private":dict(lost=0)}) for i in range(6)]
        self.steps[1]["restoration"] = dict(applied=True)
        for i in (2,3):
            self.steps[i]["recovery"] = dict(radius=2., requested=4., fraction=.5)
        self.steps[3]["joint_restoration"] = dict(applied=True)
        self.steps[4]["joint_check"] = dict(repairs_kept=True, floors_kept=False)

    def test_fallback_counted_only_when_measured(self):
        self.steps[4]["protection"]["private"]["lost"] = 1
        result = recovery_summary(self.steps, self.rows)
        self.assertEqual(result["clipped"], [3,5])
        self.assertEqual(result["winner_losses"], 0)
        self.assertNotIn("private",json.dumps(result))
        self.assertEqual(recovery_summary(self.steps[:-1],self.rows)["measured"],[3])
        self.steps[4]["selectable"] = True
        self.steps[4]["recovery"] = dict(radius=2.,requested=1.,fraction=1.)
        self.assertEqual(recovery_summary(self.steps,self.rows)["clipped"],[3])

    def test_invalid_bound_or_missing_measurement(self):
        for change in (dict(fraction=.8),dict(radius=3.,fraction=.75),
                       dict(requested=float("inf")),dict(fraction=True)):
            self.steps[3]["recovery"] = {**self.steps[2]["recovery"], **change}
            with self.assertRaises(ValueError):
                recovery_summary(self.steps,self.rows)
        del self.steps[3]["recovery"]
        with self.assertRaises(ValueError):
            recovery_summary(self.steps,self.rows)

    def test_inactive_reasons(self):
        for step in self.steps:
            step.pop("recovery",None)
        self.steps[2]["margins"][0] = 1.
        self.steps[2]["protection"]["private"]["lost"] = 1
        self.assertEqual(recovery_summary(self.steps,self.rows)["inactive"],
                         ["repairs_already_winning","winner_loss"])
