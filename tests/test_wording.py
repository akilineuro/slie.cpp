import unittest
from collections import Counter

from experiments.wording import TRAIN,TEST,groups
from experiments.wording_audit import interrupted
from experiments.wording_eval import status,summary
from experiments.wording_readout import validate


class WordingTests(unittest.TestCase):
    def test_split(self):
        g=groups()
        for a,b in zip(g["single"],g["diverse"],strict=True):
            self.assertEqual((a.prompt.splitlines()[0],a.target),(b.prompt.splitlines()[0],b.target))
            self.assertNotEqual(a.prompt.splitlines()[1],b.prompt.splitlines()[1])
        self.assertEqual(Counter(t.name.split("__")[1].split("_")[0] for t in g["diverse"]),
                         {k:12 for k in TRAIN})
        seen=[t for k in ("single","diverse","replay") for t in g[k]]
        held=[t for k in (*TEST,"control") for t in g[k]]
        for attr in (lambda t:t.left,lambda t:t.right,lambda t:t.prompt.splitlines()[0],
                     lambda t:t.prompt.splitlines()[1] if t.target in "&|^" else t.prompt):
            self.assertFalse({attr(t) for t in seen}&{attr(t) for t in held})
        for key in TEST:
            self.assertEqual(len(g[key]),24)
            for i in range(0,24,3):
                trio=g[key][i:i+3]
                self.assertEqual(len({t.prompt.splitlines()[0] for t in trio}),1)
                self.assertEqual({t.target for t in trio},set("&|^"))

    def test_validation(self):
        ids={k:i for i,k in enumerate("|&^+-*")}
        rows=[dict(bank=k,name=t.name,prompt=t.prompt,target=t.target,first=2,
                   prompt_tokens=1,ids=[0,1,ids[t.target]]) for k,v in groups().items() for t in v]
        data=dict(rows=rows,watched=ids,release=False)
        self.assertEqual(len(validate(data)["control"]),12)
        rows[0]["bank"]="switch"
        with self.assertRaises(ValueError):
            validate(data)

    def test_arithmetic(self):
        plus,times,minus=groups()["control"][:3]
        def outcome(t,line):
            return status(t,dict(line=line,ended=True))["status"]
        self.assertEqual(outcome(plus,"(delta + quantity)"),"correct")
        self.assertEqual(outcome(times,"quantity * delta"),"correct")
        self.assertEqual(outcome(minus,"quantity - delta"),"correct")
        self.assertEqual(outcome(minus,"delta - quantity"),"wrong")
        self.assertEqual(outcome(plus,"quantity * delta"),"wrong")
        for text in ("quantity + quantity","quantity + delta #","f(quantity,delta)","quantity+other","1+1"):
            self.assertEqual(outcome(plus,text),"unsupported")
        self.assertEqual(status(times,dict(line="quantity * delta",ended=False))["status"],"unfinished")

    def test_identifier_diagnostic(self):
        task=groups()["count"][0]
        for line,expected in ((" alpha_mask | beta_mask",False),(" alpha | beta",True),
                              (" (alpha ^ beta)",True),(" myalpha & beta",False)):
            self.assertEqual(interrupted(task,dict(line=line)),expected)
        with self.assertRaises(ValueError):
            summary([task],dict(rows={},traces={}))
