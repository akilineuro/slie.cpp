from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import interval_balance as b
from experiments import formula_fit as fit


class Balance(unittest.TestCase):
    def test_reserve(self):
        self.assertEqual(len(set(map(b.q.prompt,b.h.HELD+b.POOL+b.h.CONTROL))),110)
        for t in b.h.HELD:
            (left,right,fee),_,x,y,_=t
            raw=f" {y} - {x} + {fee+left+right} - 1\n".encode()
            self.assertTrue(b.h.passed(t,{b.q.prompt(t):dict(raw=raw.hex())}))
            for a,z,result in b.h.grid(t):
                self.assertEqual(result,z-a-1+left+right+fee)

    def test_selection(self):
        bank={b.q.prompt(t):dict(raw=b" 0\n".hex()) for t in b.POOL}
        train=b.prepare(bank)
        self.assertEqual(len(train),8)
        p=next(iter(train))
        for value in (train[p]," call()\n"):
            with self.assertRaises(ValueError):
                b.prepare({**bank,p:dict(raw=value.encode().hex())})

    def test_gate_requires_both_and_no_loss(self):
        base=dict(balanced=set(),controls={"a"},down_groups=set(),fee_groups=set())
        new=dict(base,balanced={"a"},down_groups={"b"},fee_groups={"c"})
        self.assertTrue(b.eligible(base,[base,base],[new,new]))
        self.assertFalse(b.eligible(base,[base],[new]))
        self.assertFalse(b.eligible(base,[new,base],[new,new]))
        for k in new:
            self.assertFalse(b.eligible(base,[base,base],[new,{**new,k:set()}]))

    def test_group_membership(self):
        tasks=b.h.HELD[:4]
        key=tasks[0][1]
        all_hits={key+"/"+str(i) for i in range(4)}
        self.assertEqual(b.complete(tasks,all_hits),{key})
        self.assertEqual(b.complete(tasks,all_hits-{key+"/2"}),set())


class ExpressionTargets(unittest.TestCase):
    def test_one_complete_line(self):
        self.assertEqual(fit.expressions({"p":" (a + b)\n"}),{"p":" (a + b)"})
        for text in ("", "   \n"," x"," x\r\n"," x\ny\n"):
            with self.assertRaises(ValueError):
                fit.expressions({"p":text})
        with self.assertRaises(ValueError):
            fit.prepare(None,None,None,expression_only=True,body_only=True)

    def test_merged_ending(self):
        ids={"p":[1],"p (x)\n":[1,2,3,340],"p (x)":[1,2,3,4]}
        with patch("experiments.formula_fit.encode",return_value=ids):
            old,_=fit.payload(None,None,{"p":" (x)\n"},{},body_only=True)
            new,_=fit.payload(None,None,fit.expressions({"p":" (x)\n"}),{})
        self.assertEqual(old,b"span 1 1 2 3\n")
        self.assertEqual(new,b"span 1 1 2 3 4\n")

    def test_complete_comments_only(self):
        from experiments.formula_limit import code
        self.assertEqual(code(b" a + b  # total\nnext"),b" a + b\n")
        for raw in (b" x # truncated",b" x # bad\x00\n",b" x # bad\r\n"):
            self.assertEqual(code(raw),raw)
