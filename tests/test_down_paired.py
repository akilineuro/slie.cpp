from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import unittest

from experiments import down_paired as trial
from experiments.audit_down_qualification import audit_pair
from experiments.down_paired import q


class PairedTrial(unittest.TestCase):
    def setUp(self):
        def record(t, wrong):
            text = q.canonical(t)
            if wrong:
                text = text.replace(" ^ ", " & ")
            return dict(raw=text.encode().hex(),tokens=4,nll=1.0,first_ms=20.)
        before = {q.prompt(t):record(t,t in trial.REPAIRS+trial.PRIMARY+trial.CONFIRM)
                  for t in trial.TASKS}
        repeat = {q.prompt(t):before[q.prompt(t)] for t in trial.REPAIRS}
        self.pair = []
        for n in (1,4):
            candidate = SimpleNamespace(scope=q.SCOPE,parent=q.BASE,digest=str(n)*64)
            after = {q.prompt(t):dict(record(t,False),nll=.9) for t in trial.TASKS}
            results,e = q.evidence(candidate,before,after,after,1000,trial.BANKS,trial.REPAIRS[:n])
            self.pair.append(dict(before=deepcopy(before),repeat=deepcopy(repeat),after=after,
                                  shadow=deepcopy(after),results=results,evidence=asdict(e),
                                  supervised=n,fit_seconds=1.,decision="eligible for review"))

    def test_fresh_prompts_and_credit(self):
        fresh = trial.PRIMARY+trial.CONFIRM+trial.RETENTION
        self.assertTrue(set(map(q.prompt,fresh)).isdisjoint(map(q.prompt,q.TASKS)))
        self.assertEqual([d["evidence"]["repaired_cases"] for d in self.pair],[1,4])
        report = audit_pair(*self.pair)
        self.assertEqual(len(report["xor_first_operand"]["base"]),8)
        self.assertEqual(report["multiple_vs_single"]["primary"]["wins"],0)

    def test_mismatched_runs(self):
        for field in ("before","repeat","digest","supervised","fit_seconds"):
            a,b = deepcopy(self.pair)
            if field in ("before","repeat"):
                b[field][q.prompt(trial.REPAIRS[0])]["first_ms"] += 1
            elif field=="digest":
                b["evidence"]["digest"] = a["evidence"]["digest"]
            else:
                b[field] = 0
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_pair(a,b)

    def test_repeat_must_reproduce_specific_error(self):
        for data in self.pair:
            data["repeat"][q.prompt(trial.REPAIRS[0])]["raw"] = "00"
        with self.assertRaisesRegex(ValueError,"unverified"):
            audit_pair(*self.pair)

    def test_rejects_overlap_or_credit_outside_training(self):
        for banks,repairs in [(dict(trial.BANKS,primary=trial.CONFIRM),trial.REPAIRS),
                              (trial.BANKS,trial.PRIMARY)]:
            with self.assertRaisesRegex(ValueError,"groups"):
                q.evidence(None,{},{},{},1000,banks,repairs)

    def test_operator_counts_keep_unsupported_misses(self):
        from experiments.audit_down_qualification import bit_outcomes
        rows = deepcopy(self.pair[0]["before"])
        tasks = trial.PRIMARY
        rows[q.prompt(tasks[0])]["raw"] = b" x\n".hex()
        self.assertEqual(bit_outcomes(tasks,rows), {"&":3,"|":0,"^":0,"other":1})
        self.assertEqual(audit_pair(*self.pair)
                         ["operator_counts"]["multiple"]["xor_tasks"]["^"],8)
