from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import unittest

from experiments import down_span as trial
from experiments.audit_down_qualification import audit_span
from experiments.down_span import paired, q


class SpanTrial(unittest.TestCase):
    def test_fresh_banks_and_matched_replay(self):
        old = set(map(q.prompt,q.TASKS+paired.TASKS))
        self.assertTrue(old.isdisjoint(map(q.prompt,trial.PRIMARY+trial.CONFIRM+trial.RETENTION)))
        self.assertEqual(len(set(map(q.prompt,sum(trial.BANKS.values(),[])))),24)
        for repair,guard in zip(trial.REPAIRS,trial.REPLAY,strict=True):
            self.assertEqual((repair[0],guard[0]),("^","&"))
            self.assertEqual(repair[2:4],guard[2:4])

    def test_same_endpoints_and_replay(self):
        ids = {}
        for i,t in enumerate(trial.REPAIRS+trial.REPLAY):
            ids[q.prompt(t)] = (1,2)
            ids[q.prompt(t)+" "+t[2]] = (1,2,3) if i%2 else (1,2,3,4)
        guards,fits = trial.plan(ids,lambda *args:args)
        self.assertEqual([name for name,_ in fits],["operator","span"])
        for g,op,span in zip(guards,fits[0][1],fits[1][1],strict=True):
            self.assertEqual(g[1:],(2,op[2],True))
            self.assertEqual(op[1],op[2]-1)
            self.assertEqual(span,(op[0],2,op[2],False))
            self.assertGreater(op[1],span[1])
        first = trial.REPAIRS[0]
        ids[q.prompt(first)+" "+first[2]] = ids[q.prompt(first)]
        with self.assertRaises(ValueError):
            trial.plan(ids,lambda *args:args)

    def test_audit_distinguishes_earlier_tokens_from_exact_repair(self):
        tasks = sum(trial.BANKS.values(),[])
        good = {q.prompt(t):dict(raw=q.canonical(t).encode().hex(),tokens=5,nll=1.,first_ms=10.) for t in tasks}
        before = deepcopy(good)
        for t,raw in zip(trial.REPAIRS,trial.ERRORS,strict=True):
            before[q.prompt(t)]["raw"] = raw.hex()
        repeat = {q.prompt(t):before[q.prompt(t)] for t in trial.REPAIRS}
        pair = []
        for i in (1,2):
            c = SimpleNamespace(scope=q.SCOPE,parent=q.BASE,digest=str(i)*64)
            after = deepcopy(good)
            if i==1:
                t = trial.REPAIRS[0]
                after[q.prompt(t)]["raw"] = q.canonical(t).replace("^","&").encode().hex()
            results,e = q.evidence(c,before,after,after,1000,trial.BANKS,trial.REPAIRS)
            pair.append(dict(before=before,repeat=repeat,after=after,shadow=after,results=results,
                             evidence=asdict(e),decision="rejected",supervised=4,fit_seconds=1.))
        report = audit_span(*pair)
        self.assertEqual(len(report["repair_first_operand"]["operator"]),4)
        self.assertEqual(pair[0]["evidence"]["repaired_cases"],3)
        self.assertEqual(report["span_vs_operator"]["training"]["wins"],1)
        repeat[q.prompt(trial.REPAIRS[0])]["raw"] = "00"
        with self.assertRaisesRegex(ValueError,"unexpected failure"):
            audit_span(*pair)

    def test_batch_scores_reject_partial_or_corrupted_data(self):
        from unittest.mock import patch
        tasks = trial.REPAIRS[:2]
        ids = {}
        for t in tasks:
            ids[q.prompt(t)] = (1,)
            ids[q.prompt(t)+q.canonical(t)] = (1,2,3)
        header = "row\ttargets\tcorrect\tmean_nll\n0\t2\t1\t1.5\n"
        records = {q.prompt(t):{} for t in tasks}
        for invalid in ("","0\t2\t1\t0.1","1\t3\t1\t0.1","1\t2\t3\t0.1","1\t2\t1\tnan"):
            with patch.object(q.subprocess,"check_output",return_value=header+invalid):
                with self.assertRaises(ValueError):
                    q.score_rows(None,None,tasks,ids,None,records)
                self.assertFalse(any(records.values()))
        with patch.object(q.subprocess,"check_output",return_value=header+"1\t2\t0\t1.2"):
            q.score_rows(None,None,tasks,ids,None,records)
        self.assertEqual(records[q.prompt(tasks[1])],dict(tokens=2,nll=1.2))
