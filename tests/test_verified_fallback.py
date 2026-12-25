from copy import deepcopy
from dataclasses import replace
from itertools import product
import unittest

from experiments.fallback_tasks import banks, queries
from experiments.fallback_trial import assess, failures, after_retrieval
from experiments.fallback_audit import validate
from experiments.repaired_eval import compare
from experiments.wording_eval import status
from slie_cpp.bitwise_checks import verdict, select

CASES=((0,0,0),(0,1,1),(1,0,1),(1,1,0))


def row(line):
    return dict(line=line,ended=True)


class VerificationTests(unittest.TestCase):
    def test_alternative_expressions(self):
        for text in ("a ^ b","b^a","a & ~b | b & ~a","(a|b)&~(a&b)","~~a ^ b"):
            self.assertEqual(verdict("a","b",CASES,text,True),"pass")
        for text in ("a | b","a & b","~(a ^ b)","a","a | b & a"):
            self.assertEqual(verdict("a","b",CASES,text,True),"fail")

    def test_unknown_stays_untouched(self):
        for text in ("", "a b", "(", ")a", "a | ()","a()","a) ^ b","a ^ (b","a ^",
                     "a && b","a ^ b # comment","~"*257+"a", "a^b\n", "a^b; run()",
                     "a + b","a ^ 0","other ^ b","a ^ b()","a ^ b.attr","a ^ b[0]"):
            with self.subTest(text=text):
                self.assertEqual(verdict("a","b",CASES,text,True),"unknown")
        for cases in (None,(),CASES[:3],CASES[:3]+CASES[:1],CASES[:3]+((1,1,True),),
                      CASES[:3]+((1,1,-1),)):
            self.assertEqual(verdict("a","b",cases,"a | b",True),"unknown")
        self.assertEqual(verdict("a","a",CASES,"a ^ a",True),"unknown")
        self.assertEqual(verdict("a","b",CASES,"a ^ b",False),"unknown")

    def test_routing_and_replacement(self):
        good,bad,unknown=map(row,("a ^ b","a & b","some_call()"))
        for original,retry in product((good,bad,unknown),(good,bad,unknown,None)):
            expected=retry if original is bad and retry is good else original
            self.assertIs(select("a","b",CASES,original,retry),expected)
        q=replace(queries(banks())[0],left="a",right="b",cases=CASES)
        self.assertEqual(failures([q],{q.name:unknown}),[])
        self.assertEqual(failures([q],{q.name:bad}),[q])
        self.assertEqual(after_retrieval([q],{q.name:bad},{q.name:good}),[])
        self.assertEqual(after_retrieval([q],{q.name:bad},{}),[q])

    def test_independent_grader_agreement(self):
        task=banks()["exact"][0]
        t=replace(task,left="a",right="b")
        for x,y,z in product(("a","b","~b","~~a"),repeat=3):
            for op,other in product(("&","|","^"),repeat=2):
                text=f"{x} {op} {y} {other} {z}"
                observed=verdict("a","b",CASES,text,True)
                self.assertEqual(observed,"pass" if status(t,row(text))["status"]=="correct" else "fail")

    def test_fixtures(self):
        tasks=banks()
        public=queries(tasks)
        self.assertEqual(len({q.name for q in public}),96)
        for i,(q,t) in enumerate(zip(public,sum(tasks.values(),[]),strict=True)):
            self.assertFalse(hasattr(q,"target"))
            self.assertEqual(assess(q,row(f"{t.left} {t.target} {t.right}")),
                             "pass" if i<72 else "unknown")

    def test_audit_rejects_tampering(self):
        q=queries(banks())[0]
        encoded={q.prompt:[1,2]}
        record=dict(rows={q.name:dict(line="x",ended=True,tokens=1)},
                    traces={q.name:[[1,"780a",None]]},input_tokens=2,elapsed_ns=20)
        validate(record,[q],encoded)
        with self.assertRaises(ValueError):
            validate(record,[],encoded)
        for key,v in (("input_tokens",1),("elapsed_ns",0),("traces",{})):
            with self.assertRaises(ValueError):
                validate({**record,key:v},[q],encoded)
        forged=deepcopy(record)
        forged["rows"][q.name]["line"]="y"
        with self.assertRaises(ValueError):
            validate(forged,[q],encoded)

    def test_heldout_gate(self):
        base={k:dict(correct=1,passed=["a"],triples=0)
              for k in ("source","renamed","operands","phrasing","math")}
        trained={k:dict(correct=12,passed=list("abcdefghijkl"),triples=4) for k in base}
        self.assertTrue(compare(base,trained)["passed"])
        for group in ("renamed","operands","phrasing"):
            self.assertFalse(compare(base,{**trained,group:base[group]})["passed"])
        trained["math"]=dict(correct=1,passed=["b"],triples=0)
        self.assertFalse(compare(base,trained)["passed"])

    def test_replay_covers_token_identity(self):
        from experiments.fallback_trial import replay_check
        recorded=dict(backend="cpu",model="model",adapter="adapter",release=False,
                      batches=[dict(base=dict(rows={},traces={"item":[[1,"61",None]]},
                                              input_tokens=3,elapsed_ns=1),route_ns=1)])
        fresh=deepcopy(recorded)
        fresh["batches"][0]["base"]["elapsed_ns"]=2
        replay_check(recorded,fresh)
        fresh["batches"][0]["base"]["traces"]["item"][0][0]=2
        with self.assertRaises(ValueError):
            replay_check(recorded,fresh)
