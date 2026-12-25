import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.joint_worker import examples
from slie_cpp.step_rejection import diagnostic, restoration_outcome, summarize


class JointWorker(unittest.TestCase):
    def test_separation_and_balanced_keys(self):
        train, unseen, planning, retention = examples()
        prompts = [p for p,_ in train+unseen] + [p for _,p,_ in planning+retention]
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertEqual(len(train),2)
        self.assertEqual(len(unseen),4)
        self.assertEqual([v for _,v in unseen],["3","1","1","3"])
        self.assertEqual({y for _,y in train},{"1","3"})

    def test_rejection_reports_why_correction_did_not_run(self):
        rows = [dict(repair=True),dict(repair=False)]
        steps = [dict(step=i,eligible=False,loss=8-i,margins=[1,.5],
                      protection={"sensitive":dict(passed=False,lost=0)}) for i in range(9)]
        steps[0]["margins"] = [-1,1]
        steps[2]["eligible"] = True
        steps[3]["margins"][0] = 0
        steps[4]["answer_gaps"] = [-1]
        steps[5]["protection"]["sensitive"]["lost"] = 1
        steps[6]["margins"][1] = 1
        steps[7]["margins"][0] = -1
        with TemporaryDirectory() as root:
            p = Path(root)/"step.json"
            def report():
                p.write_text(json.dumps(dict(history=steps)))
                return diagnostic(p,rows,restore_confidence=True)
            result = report()
            self.assertEqual(result["restoration"],dict(outcome="not_triggered",
                opportunities=dict(already_protected=1,incomplete_repairs=2,
                    incomplete_contrasts=1,lost_winners=1,no_parent_deficit=1,
                    budget_exhausted=1)))
            for key, value in (("eligible",True), ("margins",[-1,.5]),
                               ("answer_gaps",[0]), ("margins",[1,1]),
                               ("protection",{"profile":dict(passed=False,lost=1)})):
                original = steps[8].copy()
                steps[8][key] = value
                self.assertNotIn("budget_exhausted",report()["restoration"]["opportunities"])
                steps[8] = original
            self.assertNotIn("sensitive",json.dumps(result))
            steps[7]["margins"][0] = .01
            self.assertIsNone(report())
            steps[7]["joint_restoration"] = dict(applied=False)
            self.assertEqual(report()["restoration"]["outcome"],"forecast_rejected")
            steps[7]["joint_restoration"]["applied"] = True
            steps[8]["joint_check"] = dict(repairs_kept=True,floors_kept=False)
            self.assertEqual(report()["restoration"]["outcome"],"below_floor")
            self.assertEqual(report()["restoration"]["protected"],
                             dict(total=1,recovered=0,still_below=1,newly_below=0))
            steps[8]["joint_check"]["floors_kept"] = True
            self.assertIsNone(report())
            steps[8]["margins"][1] = 1.
            self.assertEqual(report()["restoration"]["protected"]["recovered"],1)

    def test_cpu_trial_is_disjoint_and_holds_out_two_new_indices(self):
        bank = examples(cpu_trial=True)
        def prompts(split):
            return [r[-2] for group in split for r in group]
        self.assertFalse(set(prompts(bank)) & set(prompts(examples())))
        self.assertEqual(len(prompts(bank)), len(set(prompts(bank))))
        train, held, _, _ = bank
        self.assertEqual({key for _,key in held} - {key for _,key in train},{"0","2"})
        self.assertEqual(len(held),6)

    def test_proposal_counts_keep_conditions_separate(self):
        from experiments.joint_worker_review import proposal_counts
        rows = [dict(repair=True),dict(repair=True),dict(repair=False,guard="profile")]
        steps = [dict(margins=[-1,-1,2]),
                 dict(step=1,margins=[1,.1,1.75],eligible=False,selectable=False,
                      protection={"profile":{"lost":0}})]
        result, = proposal_counts(steps,rows)
        self.assertEqual(result["minimum_repair"],.1)
        self.assertEqual(result["shortfall"],.25)
        self.assertEqual(result["lost"],0)
        self.assertFalse(result["protected"])
        self.assertFalse(result["native"])

    def test_public_counts_only(self):
        history = [dict(step=i,eligible=i==0,loss=5-i,protection={}) for i in range(4)]
        self.assertEqual(restoration_outcome(history),"not_triggered")
        history[2]["joint_restoration"] = dict(applied=False, private="sensitive")
        self.assertEqual(summarize(history)["joint_restoration"],"forecast_rejected")
        history[2]["joint_restoration"]["applied"] = True
        with self.assertRaises(ValueError):
            summarize(history)
        for repairs,floors,eligible,expected in (
            (False,True,False,"repair_reversed"),
            (True,False,False,"below_floor"),
            (True,True,False,"other_protection_failed"),
            (True,True,True,"measured_eligible"),
        ):
            history[3].update(joint_check=dict(repairs_kept=repairs,floors_kept=floors),
                              eligible=eligible)
            summary = summarize(history)
            self.assertEqual(summary["joint_restoration"],expected)
            self.assertNotIn("sensitive",json.dumps(summary))
        history[2]["joint_restoration"]["applied"] = False
        with self.assertRaises(ValueError):
            summarize(history)
        history[1]["joint_restoration"] = {"applied":True}
        with self.assertRaises(ValueError):
            summarize(history)
