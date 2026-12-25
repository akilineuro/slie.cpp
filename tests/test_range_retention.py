"""Replay coverage, attribution and two independent transfer requirements."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from experiments import range_retention as trial
from experiments.range_retention_eval import gate
from experiments.range_trace import classify, WATCH


class Retention(unittest.TestCase):
    def test_unseen_cases(self):
        panel = trial.r.cases()+trial.seq.fresh()+trial.fresh()
        self.assertEqual(len(panel),176)
        self.assertEqual(len({trial.r.prompt(*c) for c in panel}),176)
        self.assertEqual({n for _,n,_ in trial.fresh()},{5,8,11})

    def test_union(self):
        historical = {(0,8,True),(0,8,False)}
        base = {(4,5,True)}
        parent = {(7,5,True)}
        gains = {(48,8,True),(3,11,True)}
        child = base|parent|gains
        self.assertTrue(gate(historical,historical,base,parent,child)["passed"])
        for lost in historical:
            self.assertFalse(gate(historical,historical-{lost},base,parent,child)["passed"])
        for lost in child:
            self.assertFalse(gate(historical,historical,base,parent,child-{lost})["passed"])

    def test_encode(self):
        a=SimpleNamespace(build=trial.Path("build"),model="qwen.gguf")
        spec=dict(repairs=[(5,8,True)],protect=[(6,9,False)])
        ids=b"8 9\n12 11 220 16 17 60\n8 7 6\n12 11 220 16 18 60\n"
        with patch.object(trial.subprocess,"check_output",return_value=ids):
            self.assertEqual(trial.encode(a,spec),
                b"7 8 9 12 11 220 16 17 60\n4 8 7 6 12 11 220 16 18 60\n")
        for bad in (ids.replace(b"11 ",b"14 "),ids.replace(b"60",b"12"),ids+b"9\n"):
            with patch.object(trial.subprocess,"check_output",return_value=bad):
                with self.assertRaises(ValueError):
                    trial.encode(a,spec)

    def test_first_divergence(self):
        scores = [0.0]*len(WATCH)
        scores[WATCH.index(24)] = 2.5
        trace = [(58,scores),(19,scores),(24,scores),(11,scores)]
        decision = classify([58,19,23,11],trace)
        self.assertEqual(decision,dict(position=2,expected=23,actual=24,gap=2.5))
        for value in (-1.0, float("inf"), float("nan")):
            scores[WATCH.index(24)] = value
            with self.assertRaises(ValueError):
                classify([58,19,23,11],trace)
