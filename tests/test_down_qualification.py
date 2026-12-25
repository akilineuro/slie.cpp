from repair_fixture import TokenFixture
from pathlib import Path
import unittest

from experiments.down_qualification import (BANKS, TASKS, PRIMARY, CONFIRM, TRAIN, RETENTION,
    REPLAY, SCOPE, prompt, canonical, hit, evidence, metrics, Deployment, Repair, BASE, EvidenceRejected)
from slie_cpp.deployment import Candidate


def example(task, correct=True):
    text = canonical(task) if correct else " bad_answer\n"
    return dict(raw=text.encode().hex(),tokens=4,nll=1.0,first_ms=10.0)


class Qualification(unittest.TestCase):
    def setUp(self):
        self.d = Deployment(TokenFixture(),SCOPE,mode="manual")
        repair = Repair(SCOPE,1e10,1,(1,2),True,True,True,True)
        source = self.d.collect(repair)
        self.c = Candidate(Path("temporary"),"b"*64,BASE,SCOPE,0,(source,),final_down=True)
        self.d._issued[self.c.digest] = self.c
        self.before = {prompt(t):example(t,t in REPLAY + RETENTION) for t in TASKS}
        self.after = {prompt(t):example(t) for t in TASKS}
        for t in PRIMARY + CONFIRM:
            self.after[prompt(t)]["nll"] = .95

    def measured(self, **kwargs):
        return evidence(self.c,self.before,self.after,kwargs.get("shadow",self.after),
                        kwargs.get("peak",1000))[1]

    def test_splits_and_gate(self):
        self.assertEqual(len(set(map(prompt,TASKS))),len(TASKS))
        self.assertEqual(list(map(len,BANKS.values())), [8,4,4,8])
        e = self.measured()
        self.assertTrue(e.confirmation_passed and e.shadow_passed)
        self.assertEqual(e.net_wins, 4)
        self.assertEqual(e.repaired_cases, 1)
        self.d._validate(self.c,e)

    def test_gate_rejects_regressions(self):
        for t in [TRAIN[0], REPLAY[1], RETENTION[-1]]:
            p = prompt(t)
            saved = self.after[p]
            self.after[p] = example(t,False)
            with self.assertRaises(EvidenceRejected):
                self.d._validate(self.c,self.measured())
            self.after[p] = saved

    def test_token_replay_gate(self):
        for row in self.after.values():
            row["generated"] = [2,3]
        shadow = {key:dict(row) for key,row in self.after.items()}
        self.assertTrue(self.measured(shadow=shadow).shadow_passed)
        key = prompt(PRIMARY[0])
        shadow[key]["generated"] = [4]
        with self.assertRaises(EvidenceRejected):
            self.d._validate(self.c,self.measured(shadow=shadow))
        for invalid in (None,[],[True],[2**32],[-1],[1]*17):
            shadow[key]["generated"] = invalid
            with self.assertRaises(ValueError):
                self.measured(shadow=shadow)
        del shadow[key]["generated"]
        with self.assertRaises(ValueError):
            self.measured(shadow=shadow)

    def test_shadow_must_match_and_cover_every_prompt(self):
        shadow = dict(self.after)
        key = prompt(PRIMARY[-1])
        shadow[key] = example(PRIMARY[-1],False)
        with self.assertRaises(EvidenceRejected):
            self.d._validate(self.c,self.measured(shadow=shadow))
        del shadow[key]
        with self.assertRaises(ValueError):
            self.measured(shadow=shadow)

    def test_confirmation_loss_and_resource_limits(self):
        with self.assertRaises(EvidenceRejected):
            self.d._validate(self.c,self.measured(peak=(4<<30)+1))
        for t in CONFIRM:
            self.after[prompt(t)]["nll"]=1.0
        self.assertFalse(self.measured().confirmation_passed)
        with self.assertRaises(EvidenceRejected):
            self.d._validate(self.c,self.measured())

    def test_weighted_nll_and_partial_answer(self):
        t = PRIMARY[0]
        self.after[prompt(t)].update(tokens=12,nll=.55)
        with self.assertRaises(ValueError):
            metrics(PRIMARY,self.before,self.after)
        self.before[prompt(t)]["tokens"]=12
        self.assertAlmostEqual(metrics(PRIMARY,self.before,self.after)["gain"], .25)
        self.assertFalse(hit(t,dict(raw=canonical(t).strip().encode().hex())))

    def test_audit_rejects_misreported_scores(self):
        from dataclasses import asdict
        from copy import deepcopy
        from experiments.audit_down_qualification import audit
        groups, e = evidence(self.c,self.before,self.after,self.after,1000)
        data = dict(results=groups,evidence=asdict(e),before=self.before,after=self.after,
                    shadow=deepcopy(self.after),decision="eligible for review")
        self.assertTrue(all(audit(data)["checks"].values()))
        for change in ("value", "coverage", "loss", "decision", "shadow"):
            bad = deepcopy(data)
            if change=="value":
                bad["evidence"]["net_wins"] = 2
            elif change=="coverage":
                del bad["after"][prompt(PRIMARY[1])]
            elif change=="loss":
                bad["before"][prompt(PRIMARY[0])]["nll"] = float("nan")
            elif change=="decision":
                bad["decision"] = "rejected"
            else:
                bad["shadow"][prompt(TRAIN[0])]["raw"] = "00"
            with self.assertRaises(ValueError):
                audit(bad)
