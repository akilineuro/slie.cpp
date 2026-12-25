from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from priority_audit import summarize


class TimingAudit(unittest.TestCase):
    def setUp(self):
        self.batches = [dict(ids=[3,1],bank=[[],[]],marks=["pass","unsupported"],generated=2,finished=3),
                        dict(ids=[2],bank=[[]],marks=["wrong"],generated=4,finished=5)]

    def measure(self):
        return summarize([1,2,3],[3,1,2],2,self.batches,1,6)[0]

    def test_separates_wrong_from_unsupported(self):
        result = self.measure()
        self.assertEqual(result["first"],[1,3])
        self.assertEqual(result["wrong"],[2,5])
        self.assertEqual(result["lost"],[1,2])

    def test_no_losses(self):
        for batch in self.batches:
            batch["marks"] = ["pass"]*len(batch["ids"])
        self.assertIsNone(self.measure()["first"])
        self.assertIsNone(self.measure()["wrong"])

    def test_reject_corruption(self):
        for change in (dict(generated=2),dict(finished=float("nan")),dict(generated=True),
                       dict(finished=7),dict(marks=["timeout"]),dict(ids=[3]),dict(bank=[])):
            original = self.batches[1]
            self.batches[1] = {**original,**change}
            with self.assertRaises(ValueError):
                self.measure()
            self.batches[1] = original

    def test_permutation(self):
        with self.assertRaises(ValueError):
            summarize([1,2,3],[3,1,3],2,self.batches,1,6)
