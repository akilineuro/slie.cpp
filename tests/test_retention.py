from pathlib import Path
import sys
from unittest import TestCase

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
try:
    from slie_cpp.retention import compare,Outcome
finally:
    sys.path.pop(0)


class Retention(TestCase):
    cases = {0:"drop",1:"head",2:"head",3:"clip"}
    parent = {0:"pass",1:"wrong",2:"unsupported",3:"pass"}
    child = {i:"pass" for i in reversed(range(4))}

    def run_check(self,**kwargs):
        spec = dict(cases=self.cases,parent=self.parent,candidate=self.child,
                    acquire=("head",),retain=("drop",))
        return compare(**{**spec,**kwargs})

    def test_exact_ids(self):
        review = self.run_check()
        self.assertTrue(review.passed)
        self.assertEqual(dict(review.groups)["head"],Outcome(2,0,2,0,0))
        for bank in ({}, {**self.child,4:"pass"}, {**self.child,1:"unknown"},
                     {False:"pass",1:"pass",2:"pass",3:"pass"}):
            with self.assertRaises(ValueError):
                self.run_check(candidate=bank)

    def test_net_wins_cannot_hide_loss(self):
        for index in (0,3):
            review = self.run_check(candidate={**self.child,index:"unsupported"})
            self.assertFalse(review.passed)
            self.assertEqual(dict(review.groups)[self.cases[index]],Outcome(1,0,0,1,1))

    def test_coverage(self):
        result = self.run_check(parent={**self.parent,0:"wrong"})
        self.assertFalse(result.passed)
        self.assertEqual(result.insufficient,("drop",))
        result = self.run_check(candidate=self.parent)
        self.assertFalse(result.passed)
        self.assertEqual(result.no_gain,("head",))
        for groups in ((),("tail",),("head","head"),"head"):
            with self.assertRaises(ValueError):
                self.run_check(acquire=groups)
