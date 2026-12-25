from copy import deepcopy
import unittest

from experiments.diverse_expression import (ANCHORS, ARMS, FIXED, VARIED, GROUPS, exp, matched)
from experiments.audit_diverse import calculate, operands, parse


def bad(t):
    return dict(line=exp.answer(t).replace("^","&"),ok=False,tokens=6,ended=True)


class DiverseTrial(unittest.TestCase):
    def test_matching(self):
        q8={t.name:bad(t) for t in FIXED+VARIED}
        other=deepcopy(q8)
        other[FIXED[3].name]["ended"]=False
        q8[VARIED[4].name]["line"]=q8[VARIED[4].name]["line"].replace("&","|")
        other[VARIED[4].name]=q8[VARIED[4].name]
        result=matched(dict(q8=q8,float=other))
        for label,group in (("fixed",FIXED),("varied",VARIED)):
            self.assertEqual(set(result[label]),{t.name for i,t in enumerate(group) if i not in (3,4)})
        for i,t in enumerate(VARIED):
            if i%3:
                q8[t.name]["ended"]=False
        with self.assertRaises(ValueError):
            matched(dict(q8=q8,float=other))

    def test_semantic_checker(self):
        for a,b in zip(FIXED,VARIED,strict=True):
            name,args=operands(b.prompt)
            self.assertEqual(a.name,name)
            self.assertEqual(b.prefix,b.prompt+" "+b.left)
            self.assertEqual(parse(exp.answer(b),args),"^")
            self.assertEqual(parse(f"({b.right}|{b.left})",args),"|")
            for wrong in ("func()",f"{b.left} & {b.left}",exp.answer(b)+" == 0",exp.answer(a)):
                self.assertIsNone(parse(wrong,args))
        for symbol in "^&|":
            for x in range(16):
                for y in range(16):
                    self.assertEqual(calculate(symbol,x,y),exp.ORACLES[symbol](x,y))

    def test_transfer_is_unseen(self):
        arguments={x for t in FIXED+VARIED+ANCHORS for x in (t.left,t.right)}
        self.assertTrue(all(arguments.isdisjoint((t.left,t.right)) for label in ("transfer","transfer_controls")
                            for t in GROUPS[label]))

    def test_gate_uses_each_arms_witnesses(self):
        selected={k:(group,{t.name for t in GROUPS[group][:2]}) for k,group in ARMS.items()}
        with self.assertRaises(ValueError):
            exp.decide({}, {}, None, groups=GROUPS,jobs=ARMS,repairs={"fixed":selected["fixed"]})
        selected["varied"]=("alternate",selected["fixed"][1])
        with self.assertRaises(ValueError):
            exp.decide({}, {}, None,groups=GROUPS,jobs=ARMS,repairs=selected)
