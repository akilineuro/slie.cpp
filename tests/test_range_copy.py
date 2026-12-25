"""Checks for the fourth range transfer trial."""
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import unittest

from experiments import range_copy as trial
from experiments.range_copy_eval import judge, starts


class CopyTrial(unittest.TestCase):
    def test_splits(self):
        prior = sum(trial.history,[])
        fresh = trial.fresh()
        self.assertEqual(len(prior),176)
        self.assertEqual(len(fresh),48)
        self.assertEqual(len({trial.r.prompt(*case) for case in prior+fresh}),224)
        self.assertEqual({i for i,n,h in fresh if n==8},set(range(64,96)))
        self.assertEqual({n for _,n,_ in fresh},{4,8,12})

    def test_ownership(self):
        a = SimpleNamespace(build=Path("build"),model="qwen.gguf")
        spec = dict(train=[(48,8,True)],protect=[(50,8,True)])
        raw = b"1 2\n58 19 23 11 220 19 24 60 151645\n3 4\n58 20 15 11 220 20 16 60 151645\n"
        with patch.object(trial.subprocess,"check_output",return_value=raw):
            data,n = trial.encode(a,spec)
            self.assertEqual(n,2)
            self.assertEqual(data,b"2 1 2 58 19 23\n5 1 2 58 19 23 11 220 19 24 60 151645\n"
                                  b"2 3 4 58 20 15 11 220 20 16 60 151645\n")
        for bad in [raw.replace(b"19 23",b"19 24"),raw.replace(b"151645",b"0"),raw+b"2\n"]:
            with patch.object(trial.subprocess,"check_output",return_value=bad):
                with self.assertRaises(ValueError):
                    trial.encode(a,spec)

    def test_transfer_needs_new_answers_not_only_correct_prefixes(self):
        case = dict(start=48,length=8,hit=True)
        train = {(48,8,True)}
        self.assertEqual(starts([dict(case,text="[48, 49]")]),train)
        self.assertFalse(starts([dict(case,text="[49, 50]")]))
        required = {(0,8,False)}
        base,parent = {(1,4,True)},{(2,12,True)}
        gains = {(3,4,True),(64,8,True)}
        child = base|parent|gains
        def passes(history=required,openings=train,answers=child):
            return judge(required,history,train,openings,base,parent,answers)["passed"]
        self.assertTrue(passes())
        self.assertFalse(passes(history=set()))
        self.assertFalse(passes(openings=set()))
        for k in child:
            self.assertFalse(passes(answers=child-{k}))

    def test_error_shapes(self):
        from experiments.range_copy_eval import errors
        cases = [(i,4,True) for i in range(7)]
        rows = [dict(start=i,length=4,hit=True,text=str(list(range(i+a,i+b))),
                     finish="length" if i==5 else "stop",ok=i==0)
                for i,(a,b) in enumerate([(0,4),(1,4),(0,5),(0,3),(1,5),(0,4),(2,4)])]
        self.assertEqual(errors(rows,cases),dict(correct=1,skip_first=1,extra_last=1,
                         missing_last=1,shifted=1,truncated=1,other=1))
        rows[1]["ok"] = True
        with self.assertRaises(ValueError):
            errors(rows,cases)
