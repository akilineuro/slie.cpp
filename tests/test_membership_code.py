import unittest
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_code import (fixtures,values,task,target,source_rows,q,answer)
from experiments.audit_membership_code import assess,score,result,verify_cost
from experiments.membership_replay import expanded
from experiments.membership_cycle import fresh,summary,training,match


def row(text):
    return dict(raw=text.encode().hex(),generated=[12])


def records(cases):
    return {q.prompt(task(c)):row(target(c)) for c in cases}


class MembershipCode(unittest.TestCase):
    def test_fresh_contrasts(self):
        old,new=list(fixtures()),list(fresh())
        self.assertEqual(len(records(old+new)),45)
        for i in range(0,18,3):
            many,nested,few=new[i:i+3]
            self.assertEqual(many[1:4],nested[1:4])
            self.assertEqual([answer(c) for c in (many,nested,few)],["indexed","scan","scan"])
            self.assertEqual(values(many)[0],values(few)[0])
        self.assertEqual(summary(new,records(new))[1],6)

    def test_verdict(self):
        few,many,*_=fixtures()
        self.assertEqual(result(few,row(" set(passes)\n")),"slow")
        self.assertEqual(result(many,row(" set(passes)\n")),"pass")
        nested=list(fixtures())[8]
        self.assertEqual(result(nested,row(" set(rows)\n")),"invalid")
        for text in (" passes"," set(queries)\n"," set(passes) if queries else passes\n",
                     " passes()\n"," passes + []\n"," passes # note\n"):
            self.assertEqual(result(few,row(text)),"unknown")

    def test_ambiguous_timing(self):
        few,many,*_=fixtures()
        good=[dict(scan=1,indexed=3)]*6
        verify_cost(few,good)
        for case,cost in ((many,good),(few,good[:-1]),(few,good[:5]+[dict(scan=2,indexed=3)])):
            with self.assertRaises(ValueError):
                verify_cost(case,cost)

    def test_partition_and_gate(self):
        cases=list(fixtures())
        data=records(cases)
        data[q.prompt(task(cases[0]))]=row(" set(passes)\n")
        data[q.prompt(task(cases[1]))]=row(" truncated")
        train,guards=source_rows(data)
        self.assertEqual((len(train),len(guards)),(1,7))
        self.assertEqual(set(train.values()),{" passes\n"})
        perfect=records(cases)
        def table(bank):
            return {s:score(bank,s) for s in ("fit","primary","confirmation")}
        for i in (9,18):
            data[q.prompt(task(cases[i]))]=row(" broken")
        self.assertTrue(assess(table(data),table(perfect)))
        perfect[q.prompt(task(cases[17]))]=row(" set(paths)\n")
        self.assertFalse(assess(table(data),table(perfect)))
        with self.assertRaises(ValueError):
            match(data,perfect,data)

    def test_second_fit_excludes_confirmation(self):
        cases=list(fixtures())
        bank=records(cases)
        for i in (17,26):
            c=cases[i]
            bank[q.prompt(task(c))]=row(f" set({c[2]})\n")
        bank[q.prompt(task(cases[16]))]=row(" names\n")
        train,guards=training(bank)
        self.assertEqual(len(train),1)
        self.assertEqual(len(guards),16)
        self.assertEqual(set(train.values()),{" paths\n"})
        self.assertFalse(set(records(cases[18:])) & (train.keys()|guards.keys()))
        bank[q.prompt(task(cases[19]))]=row(" cells\n")
        target2,more=expanded(bank)
        self.assertEqual(target2,train)
        self.assertEqual(len(more.keys()-guards.keys()),7)
        self.assertTrue(guards.keys()<=more.keys())
        self.assertTrue(more.keys().isdisjoint(records(fresh())))
