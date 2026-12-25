from pathlib import Path
import sys
import unittest
from collections import Counter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_labels import CASES, ORDERS, fixture, fit_rows, panel, winner
from experiments.audit_membership_labels import summarize, gate, validate_scores, method_margin
from experiments.membership_balanced import balanced


class MembershipLabels(unittest.TestCase):
    def setUp(self):
        self.rows=panel()
        self.tokens=[10,20]
        self.base={k:dict(scores=[1.0,0.0],greedy=10) for k in self.rows}

    def test_mapping(self):
        self.assertEqual(len(self.rows),216)
        for i,(_,_,kind) in enumerate(CASES):
            labels=[]
            for k,(swap,reverse) in enumerate(ORDERS):
                row=self.rows[f"direct/{i}/{k}"]
                options=row["prompt"].splitlines()[1:3]
                chosen=next(x for x in options if x.startswith("AB"[row["label"]]+"."))
                self.assertEqual("set(keys)" in chosen,bool(winner(kind)))
                labels.append((row["label"],options.index(chosen)))
            self.assertEqual(len(set(labels)),4)

    def test_cost_shapes(self):
        for _,n,kind in CASES:
            keys,queries=fixture(n,kind)
            self.assertEqual(len(keys),n)
            hits=sum(x in keys for x in queries)
            self.assertEqual(hits,dict(half=n//2,absent=0,late=384,first=1,early=2,lists=2)[kind])

    def test_training_only(self):
        train,guards=fit_rows(self.rows,self.base,self.tokens)
        self.assertEqual((len(train),len(guards)),(12,12))
        self.assertEqual(set(train.values()),{" B"})
        full=balanced(self.rows)
        self.assertEqual(Counter(full.values()),{" A":12," B":12})
        self.assertEqual(set(full),set(train)|set(guards))
        for key,r in self.rows.items():
            mode,i,_=key.split("/")
            self.assertEqual(r["prompt"] in full,mode=="direct" and int(i)<6)

    def test_constant_label_and_method(self):
        result,_,_=summarize(self.base,self.rows,self.tokens,"direct",1)
        self.assertEqual((result["correct"],result["all_four"],result["A"]),(12,0,24))
        self.assertEqual(method_margin(self.base,"direct",0),0)
        for k,(swap,_) in enumerate(ORDERS):
            self.base[f"direct/0/{k}"]["scores"]=[2,1] if swap else [1,2]
        self.assertEqual(method_margin(self.base,"direct",0),1)

    def test_replay_corruption(self):
        self.assertEqual(validate_scores((self.base,self.base),self.rows,self.tokens),0)
        key=next(iter(self.rows))
        for bad in (dict(scores=[2,0],greedy=10),dict(scores=[float("nan"),0],greedy=10),
                    dict(scores=[1,0],greedy=20)):
            with self.assertRaises(ValueError):
                validate_scores((self.base,{**self.base,key:bad}),self.rows,self.tokens)

    def test_gate(self):
        tables={}
        for split in ("primary","confirmation"):
            for control in ("base-direct","base-neutral"):
                tables[split,control]=({},{"old"},set())
            tables[split,"new"]=({},{"old","new"},{1})
        self.assertTrue(gate(tables,"new")[0])
        tables["confirmation","new"]=({},{"new"},{1})
        self.assertFalse(gate(tables,"new")[0])
