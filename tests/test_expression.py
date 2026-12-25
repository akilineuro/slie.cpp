from copy import deepcopy
import unittest

from experiments.expression_repair import (ALL, CASES, EXPRESSIONS, GROUPS, JOBS, answer, decide,
                                           selection, witness)


def line(text,correct=False):
    return dict(line=text,ok=correct,tokens=6,ended=True)


class ExpressionRepair(unittest.TestCase):
    def test_witness(self):
        t=GROUPS["train"][0]
        bad=line(answer(t).replace("^","&"))
        self.assertEqual(witness(t,bad),dict(x=0,y=1,got=0,expected=1))
        for record in [line(answer(t),True),line(" left_mask != right_mask"),
                       line(" something()"),dict(bad,ended=False),line(" left_mask & left_mask")]:
            self.assertIsNone(witness(t,record))

    def test_modes_and_selection(self):
        rows={t.name:line(answer(t).replace("^","&")) for t in GROUPS["train"]}
        first,second=GROUPS["train"][:2]
        rows[first.name]=line(answer(first),True)
        other=deepcopy(rows)
        other[second.name]=line(answer(second),True)
        failed,fixed=selection({"q8":rows,"float":other})
        self.assertEqual(len(failed),10)
        self.assertNotIn(second.name,failed)
        self.assertEqual(fixed,GROUPS["replay"]+[first])
        self.assertTrue({t.name for t in CASES}.isdisjoint(t.name for t in ALL))
        self.assertEqual(len({t.prompt for t in ALL}),len(ALL))

    def test_transfer_and_loss(self):
        base={t.name:line("") for t in ALL}
        success=deepcopy(base)
        for k in ("train","primary","transfer"):
            for t in GROUPS[k]:
                success[t.name]=line(answer(t),True)
        scores={label:{t.name:(1 if label=="base" else .9) for t in EXPRESSIONS}
                for label in ["base",*JOBS]}
        output={backend:dict(base=base,guard=deepcopy(success),projected=deepcopy(success))
                for backend in ("metal","cpu")}
        failed={t.name for t in GROUPS["train"]}
        self.assertTrue(all(decide(output,scores,failed)["passed"].values()))
        self.assertFalse(any(decide({"cpu":output["cpu"]},scores,failed)["passed"].values()))
        for t in GROUPS["transfer"]:
            output["metal"]["guard"][t.name]=line("")
        self.assertFalse(decide(output,scores,failed)["passed"]["guard"])
        t=GROUPS["primary_controls"][0]
        base[t.name]=line(answer(t),True)
        self.assertFalse(decide(output,scores,failed)["passed"]["projected"])
        output["cpu"]["guard"][t.name]=line("",True)
        with self.assertRaises(ValueError):
            decide(output,scores,failed)
