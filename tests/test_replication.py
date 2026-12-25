import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.replication import review


class ReplicationTest(unittest.TestCase):
    cases = {1:"train",2:"fresh",3:"fresh",4:"prior",5:"prior"}
    parent = {1:"wrong",2:"wrong",3:"unsupported",4:"pass",5:"pass"}

    def run_review(self,first,second):
        return review(self.cases,self.parent,{101:first,202:second},acquire=("fresh",))

    def test_different_repairs(self):
        r = self.run_review(self.parent|{2:"pass"},self.parent|{3:"pass"})
        self.assertEqual(r.shared_gains,())
        self.assertEqual(r.unstable_passes,(2,3))
        self.assertEqual(r.missing_groups,("fresh",))
        self.assertFalse(r.passed)

    def test_regression_in_one_seed(self):
        a = self.parent|{2:"pass",4:"wrong"}
        r = self.run_review(a,a|{5:"unsupported"})
        self.assertEqual(r.shared_gains,(2,))
        self.assertEqual(r.shared_losses,(4,))
        self.assertEqual(r.any_losses,(4,5))
        self.assertEqual(r.unstable_passes,(5,))
        self.assertFalse(r.passed)

    def test_shared_gain(self):
        a = self.parent|{2:"pass"}
        self.assertTrue(self.run_review(a,a|{1:"pass"}).passed)

    def test_reject_incomplete_or_invalid_runs(self):
        for runs in ({0:self.parent},{1:self.parent,2:{}},{1:self.parent,2:self.parent|{2:"maybe"}},
                     {False:self.parent,3:self.parent},{0:self.parent,2**32:self.parent}):
            with self.assertRaises(ValueError):
                review(self.cases,self.parent,runs,acquire=("fresh",))
