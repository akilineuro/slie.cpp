import unittest

from experiments.contract_probe import banks
from experiments.contract_readout import gram,predict,metrics,LABELS,RIDGE
from experiments.contract_branches import finish,summarize


class ProbeTests(unittest.TestCase):
    def test_crossed_prompts(self):
        cases = {**banks(),**banks(True)}
        self.assertEqual(len({t.prompt for tasks in cases.values() for t in tasks}),192)
        for dev,new,names,words in zip(cases["development"],cases["transfer"],
                                       cases["names"],cases["wording"],strict=True):
            self.assertEqual({t.target for t in (dev,new,names,words)},{dev.target})
            for a,b in ((dev,words),(new,names)):
                self.assertEqual(a.prompt.splitlines()[0],b.prompt.splitlines()[0])
                self.assertNotEqual(a.prompt.splitlines()[1],b.prompt.splitlines()[1])
            for a,b in ((dev,names),(new,words)):
                self.assertEqual(a.prompt.splitlines()[1],b.prompt.splitlines()[1])
                self.assertNotEqual(a.prompt.splitlines()[0],b.prompt.splitlines()[0])

    def test_known_ridge_solution(self):
        vectors = [[1,0,0],[0,2,0],[0,0,3],[3,4,0]]
        kernel = gram(vectors)
        for unknown in LABELS:
            values = predict(kernel,[*LABELS,unknown],[0,1,2],[3])[3]
            self.assertAlmostEqual(values["^"],0.6/(1+RIDGE))
            self.assertAlmostEqual(values["&"],0.8/(1+RIDGE))
            self.assertAlmostEqual(values["|"],0.)
        with self.assertRaises(ValueError):
            predict(kernel,LABELS,[0,1,2],[1])
        with self.assertRaises(ValueError):
            predict(kernel,LABELS,[0,1],[2])
        for bad in ([[0,0]],[[float("nan")]],[[1],[1,2]]):
            with self.assertRaises(ValueError):
                gram(bad)

    def test_ties_are_not_wins(self):
        rows = [dict(name=f"case_{op}",target=op) for op in LABELS]
        scores = [{k:int(k==op) for k in LABELS} for op in LABELS]
        self.assertEqual(metrics(rows,scores,range(3)),dict(correct=3,triples=1))
        scores[0]["|"]=1
        self.assertEqual(metrics(rows,scores,range(3)),dict(correct=2,triples=0))
        with self.assertRaises(ValueError):
            metrics(rows,scores,range(2))

    def test_extension_is_checked(self):
        t = banks()["development"][0]
        row = dict(form="grouped",first=2,prompt_tokens=1,ids=[0,1,5],bank="test")
        tail = [[6,(" "+t.right+") & 255\n").encode().hex(),None]]
        a = finish(t,row,False,[[5,b" ^".hex(),None]]+tail)
        b = finish(t,row,True,[tail[0].copy()])
        self.assertEqual(b["proof"]["y"],256)
        result = summarize([(t,row)],[a],[b])["test_grouped"]
        self.assertEqual(result["wrong_after_selection"],1)
        self.assertEqual(result["forced"],0)
        b["trace"][0][0]=7
        with self.assertRaises(ValueError):
            summarize([(t,row)],[a],[b])
