import math
import unittest
from experiments import grouped_expression as trial


class GroupedExpressionTests(unittest.TestCase):
    def test_two_exact_sequences(self):
        self.assertAlmostEqual(trial.pair_nll([-math.log(.2),-math.log(.3)]),math.log(2))
        self.assertAlmostEqual(trial.pair_nll([10000,10000]),10000-math.log(2))
        for bad in ([0.,0.],[math.nan,5],[1],[2,math.inf],[True,4],[-1,3]):
            with self.assertRaises(ValueError):
                trial.pair_nll(bad)

    def test_unbounded_bitwise_result(self):
        t = trial.FRESH[0]
        line = " ("+trial.exp.answer(t).strip()+")"
        def score(text):
            row = dict(ended=True,line=text,tokens=7,ok=trial.prior.verify(t,text))
            return trial.correct({t.name:row},[t])
        self.assertEqual(score(line),{t.name})
        self.assertFalse(score(line+" & 0xFFFFFFFF"))
        self.assertFalse(score(line+".bit_count()"))
        with self.assertRaises(ValueError):
            trial.correct({},[t])

    def test_trace_validation(self):
        t = trial.FRESH[0]
        line = trial.exp.answer(t)
        rows = {t.name:dict(ended=True,line=line,tokens=1,ok=True)}
        trace = {t.name:[[1,(line+"\n").encode().hex(),None]]}
        self.assertEqual(trial.correct(rows,[t],trace),{t.name})
        trace[t.name][0][1] = "0a"
        with self.assertRaises(ValueError):
            trial.correct(rows,[t],trace)
