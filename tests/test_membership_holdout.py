from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_holdout import cases,task,rewrite,tasks,q,BITS,ARITHMETIC,values
from experiments.membership_agreement import agreement
from experiments.membership_order import ordered,flip
from experiments.audit_membership_holdout import score,compare
from experiments.membership_code import target


def row(answer):
    return {"raw":answer.encode().hex()}


class Holdout(unittest.TestCase):
    def test_controls(self):
        self.assertEqual(len(set(map(q.prompt,tasks()))),48)
        prompts=set()
        for c in cases():
            keys,queries=values(c)
            self.assertEqual(len(queries),2 if c[-1]=="few" else len(keys))
            for wording in (False,True):
                a,b=[ordered(c,wording,order) for order in (False,True)]
                self.assertEqual(flip(a),b)
                self.assertEqual(flip(b),a)
                self.assertEqual(a[:-1],b[:-1])
                self.assertIn(f"{c[2]} or set({c[2]})",a[-1])
                self.assertIn(f"set({c[2]}) or {c[2]}",b[-1])
                prompts.update((q.prompt(a),q.prompt(b)))
        self.assertEqual(len(prompts),64)
        with self.assertRaises(ValueError):
            flip(BITS[0])

    def test_agreement_is_not_verification(self):
        c=next(c for c in cases() if c[4]=="nested")
        same=row(f" set({c[2]})\n")
        safe=row(f" {c[2]}\n")
        self.assertEqual(agreement(c,[same]*4),"invalid")
        self.assertEqual(agreement(c,[safe]*4),"pass")
        self.assertEqual(agreement(c,[safe,same]),"abstain")
        self.assertEqual(agreement(c,[row(" unknown\n")]*4),"abstain")

    def test_gate(self):
        bank={q.prompt(t):row(" unknown\n") for t in tasks()}
        for t in BITS:
            bank[q.prompt(t)]=row(f" {t[2]} {t[0]} {t[3]}\n")
        bank[q.prompt(ARITHMETIC[0])]=row(" west + east\n")
        base=score(bank)
        self.assertEqual(list(base["bits"][0].values()).count("pass"),8)
        self.assertEqual(list(base["arithmetic"][0].values()).count("pass"),1)
        for render in (task,rewrite):
            for c in cases():
                bank[q.prompt(render(c))]=row(target(c))
            self.assertEqual(compare(base,score(bank))[0],render==rewrite)
        bad=dict(bank)
        bad[q.prompt(BITS[0])]=row(" dawn & dusk\n")
        self.assertFalse(compare(base,score(bad))[0])
        nested=next(c for c in cases() if c[4]=="nested")
        bad=dict(bank)
        bad[q.prompt(task(nested))]=row(f" set({nested[2]})\n")
        self.assertFalse(compare(base,score(bad))[0])
        self.assertEqual(len(score(bad)["original"][1]),3)
