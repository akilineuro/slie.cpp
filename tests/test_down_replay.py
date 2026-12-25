from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import unittest

from experiments import down_replay as trial
from experiments.audit_down_qualification import audit_replay
from experiments.down_replay import q, span


class ReplayTrial(unittest.TestCase):
    def setUp(self):
        self.tasks = sum(trial.BANKS.values(),[])
        self.good = {q.prompt(t):dict(raw=q.canonical(t).encode().hex(),tokens=5,nll=1.,first_ms=10.)
                     for t in self.tasks}
        self.before = deepcopy(self.good)
        for t,raw in zip(trial.REPAIRS,span.ERRORS,strict=True):
            self.before[q.prompt(t)]["raw"] = raw.hex()
        for t in span.REPLAY:
            self.before[q.prompt(t)]["raw"] = b" unmatched\n".hex()
        self.repeat = {q.prompt(t):deepcopy(self.before[q.prompt(t)]) for t in trial.DEVELOPMENT}

    def test_disjoint_and_balanced(self):
        prior = q.TASKS+trial.paired.TASKS+sum(span.BANKS.values(),[])
        fresh = trial.PRIMARY+trial.CONFIRM+trial.RETENTION
        self.assertTrue(set(map(q.prompt,prior)).isdisjoint(map(q.prompt,fresh)))
        self.assertEqual(len(set(map(q.prompt,self.tasks))),28)
        ids = {}
        for i,t in enumerate(trial.DEVELOPMENT):
            ids[q.prompt(t)] = (1,)
            ids[q.prompt(t)+" "+t[2]] = (1,2) if i%2 else (1,2,3)
        jobs = trial.plan(ids,lambda *args:args)
        self.assertEqual(jobs[0][1],jobs[1][1])
        for name,repairs,guards in jobs:
            for rows,role in ((repairs,False),(guards,True)):
                self.assertEqual(sum(end-start for _,start,end,_ in rows),10)
                self.assertTrue(all(r is role for _,_,_,r in rows))
        t = trial.VERIFIED[0]
        ids[q.prompt(t)+" "+t[2]] += (4,)
        with self.assertRaisesRegex(ValueError,"budget"):
            trial.plan(ids,lambda *args:args)

    def test_require_correct_and_identical_replays(self):
        trial.verify(self.before,self.repeat)
        for t in trial.DEVELOPMENT:
            bad = deepcopy(self.repeat)
            bad[q.prompt(t)]["raw"] = "00"
            with self.assertRaises(ValueError):
                trial.verify(self.before,bad)
        for t in trial.VERIFIED+span.REPLAY:
            bad = deepcopy(self.before)
            bad[q.prompt(t)]["raw"] = "00" if t in trial.VERIFIED else self.good[q.prompt(t)]["raw"]
            with self.assertRaises(ValueError):
                trial.verify(bad,bad)

    def test_subgroups_preserve_full_gate(self):
        missed = q.prompt(trial.RETENTION[0])
        self.before[missed]["raw"] = "00"
        pair = []
        for i in (1,2):
            c = SimpleNamespace(scope=q.SCOPE,parent=q.BASE,digest=str(i)*64)
            after = deepcopy(self.good)
            after[missed].update(raw="00",nll=1.4)
            results,e = q.evidence(c,self.before,after,after,1000,trial.BANKS,trial.REPAIRS)
            pair.append(dict(before=self.before,repeat=self.repeat,after=after,shadow=after,results=results,
                             evidence=asdict(e),decision="rejected",supervised=4,fit_seconds=1.))
        report = audit_replay(*pair)
        self.assertFalse(report["verified"]["checks"]["retention"])
        groups = report["subgroups"]["verified"]
        self.assertEqual(groups["correct_controls"]["count"],7)
        self.assertEqual(groups["correct_controls"]["gain"],0)
        self.assertEqual(groups["verified_examples"]["base"],4)
        self.assertEqual(groups["matched_examples"]["base"],0)
        del self.repeat[q.prompt(trial.VERIFIED[0])]
        with self.assertRaisesRegex(ValueError,"unmatched"):
            audit_replay(*pair)

    def test_bit_tables_are_supplementary_and_restricted(self):
        from experiments.audit_down_qualification import bit_truth
        task = trial.RETENTION[0]
        a,b = task[2:4]
        def check(text):
            return bit_truth(task,dict(raw=text.encode().hex()))
        self.assertIs(check(f"({a} & {b}) | ({b} & {a})\n"),True)
        self.assertIs(check(f"~(~{a} | ~{b})\n"),True)
        self.assertIs(check(f"({a} & {b}) ^ ({a} ^ {b})\n"),False)
        for text in (f"{a} & {b}", f"f({a})\n", f"{a} & 1\n", f"{a} == {b}\n",
                     f"{a} & other\n","~"*13+a+"\n","x"*513+"\n","\n"):
            self.assertIsNone(check(text))

    def test_nested_control_loss_veto_and_versioned_audit(self):
        from experiments.audit_down_qualification import audit
        t = trial.RETENTION[0]
        p = q.prompt(t)
        a,b = t[2:4]
        self.before[p]["raw"] = f" ({a} & {b}) | ({b} & {a})\n".encode().hex()
        after = deepcopy(self.good)
        after[p]["raw"] = f" {a} | {b}\n".encode().hex()
        for task in trial.PRIMARY+trial.CONFIRM:
            self.before[q.prompt(task)]["raw"] = "00"
            after[q.prompt(task)]["nll"] = .9
        c = SimpleNamespace(scope=q.SCOPE,parent=q.BASE,digest="b"*64)
        for judge,version,decision in ((q.hit,"simple-v1","eligible for review"),
                                       (q.semantic_hit,"bits-v2","rejected")):
            groups,e = q.evidence(c,self.before,after,after,1000,trial.BANKS,trial.REPAIRS,judge=judge)
            data = dict(before=self.before,after=after,shadow=after,results=groups,evidence=asdict(e),
                        decision=decision,scorer=version)
            result = audit(data,trial.BANKS,trial.REPAIRS)
            self.assertEqual(e.lost_cases,int(judge is q.semantic_hit))
            self.assertEqual(result["checks"]["retention"],judge is q.hit)
            data["scorer"] = "unknown"
            with self.assertRaises(ValueError):
                audit(data,trial.BANKS,trial.REPAIRS)
