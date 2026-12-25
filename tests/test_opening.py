import unittest

from experiments import opening_eval as evaluation
from experiments import opening_matched as matched
from experiments.opening_replay import compare, OPEN, exp


def token(i,text):
    return [i,text.encode().hex(),None]


class OpeningTests(unittest.TestCase):
    def test_intervention_uses_complete_expression(self):
        task = evaluation.Pair("delta","a","b","^")
        before = {task.name:[token(9," 0\n")]}
        opening = token(320,OPEN)
        after = {task.name:[opening,token(4,"a ^ b)\n")]}
        summary,rows = compare([task],before,after,320)
        self.assertEqual(summary,dict(free=0,forced=1,wins=["delta"],losses=[]))
        self.assertEqual(rows["delta"]["free"]["proof"]["expected"],1)
        after["delta"][-1]=token(5,"a ^ b) & 255\n")
        summary,rows = compare([task],before,after,320)
        self.assertEqual(summary["forced"],0)
        self.assertEqual(rows["delta"]["forced"]["proof"]["y"],256)
        after["delta"][-1]=token(5,"a ^ b)")
        self.assertEqual(compare([task],before,after,320)[1]["delta"]["forced"]["proof"]["status"],"unfinished")

    def test_invalid_branch(self):
        task = evaluation.Pair("delta","a","b","^")
        start = token(320,OPEN)
        natural = {"delta":[start,token(1,"a ^ b)\n")]}
        for bad in ({},{"delta":[]},{"delta":[token(321,OPEN)]},
                    {"delta":[start,token(2,"a & b)\n")]},{"delta":[start]*(exp.LIMIT+1)}):
            with self.assertRaises(ValueError):
                compare([task],natural,bad,320)

    def test_contract_swap(self):
        development,fresh = evaluation.tasks()
        self.assertEqual((len(development),len(fresh)),(48,32))
        batch = matched.tasks()
        self.assertEqual(len(set(t.prompt for t in batch)),48)
        for i in range(0,len(batch),3):
            triple = batch[i:i+3]
            self.assertEqual(len({t.prompt.splitlines()[0] for t in triple}),1)
            self.assertEqual({t.target for t in triple},{"&","|","^"})
        def evaluate(use_target):
            return matched.summarize({t.name:dict(ended=True,line=f"{t.left} {t.target if use_target else '|'} {t.right}") for t in batch})
        for result in evaluate(True).values():
            self.assertEqual(result["all_three"],8)
            self.assertEqual(result["identical_lines"],0)
        for result in evaluate(False).values():
            self.assertEqual(result["all_three"],0)
            self.assertEqual(result["identical_lines"],8)
            self.assertEqual(result["or"],8)

    def test_semantic_collapse(self):
        from experiments.opening_semantics import classify,response
        rows = {}
        for t in matched.tasks():
            line = {op:expr for op,expr in zip(("^","&","|"),
                (f"({t.left} & {t.right}) | ({t.left} ^ {t.right})",
                 f"{t.right} | {t.left}",f"{t.left} | {t.right}"))}[t.target]
            rows[t.name] = dict(ended=True,line=line)
        for r in response(rows).values():
            self.assertEqual(r["constant"],{"or":8})
            self.assertEqual(r["correct_triples"],0)
        self.assertEqual(classify(t,dict(ended=True,line="0")),"other")
        self.assertEqual(classify(t,dict(ended=True,line="sum(x)")),"unknown")
        self.assertEqual(classify(t,dict(ended=False,line=line)),"unknown")
        self.assertEqual(classify(t,dict(ended=True,line=f"({t.left} | {t.right}) & 255")),"other")
