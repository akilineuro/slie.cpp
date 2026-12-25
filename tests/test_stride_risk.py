from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from stride_risk import indexed, ordinal, losses
from stride_target import targeted
from stride_target_eval import review


class ReplayRisk(unittest.TestCase):
    def test_paired(self):
        a,b = list(indexed()),list(ordinal.tasks())
        self.assertEqual(len(a),64)
        for x,y in zip(a,b,strict=True):
            self.assertEqual(x[:4],y[:4])
            s = x[1]
            self.assertIn(f"0, {s}, {2*s}, {3*s}, ...",x[-1])
            self.assertEqual(x[-1].split("Select indices")[0],y[-1].split("From the result")[0])

    def test_lost_vs_equivalent(self):
        verdicts = dict(parent=["pass","pass","wrong"],full=["pass","unsupported","pass"])
        lines = dict(parent=[b"a\n",b"b\n",b"c"],full=[b"A\n",b"c",b"d"])
        self.assertEqual(losses(verdicts,lines),dict(ids=[0,1],lost=[1],changed=[0,1],gained=[2]))
        lines["parent"][0] = b"a"
        with self.assertRaises(ValueError):
            losses(verdicts,lines)

    def test_prefix_only(self):
        banks = dict(parent=[[[5],[7],[8]]],full=[[[5],[6],[9]]])
        data,positions = targeted([[1,2]],banks,[0])
        self.assertEqual(data.split(),b"keep-at-int4 2 3 1 2 5".split())
        self.assertEqual(positions,[[0,1,7,6]])
        for ids in ([],[-1],[1],[0,0]):
            with self.assertRaises(ValueError):
                targeted([[1]],banks,ids)
        for other in ([[5]],banks["parent"][0]):
            with self.assertRaises(ValueError):
                targeted([[1]],dict(banks,full=[other]),[0])

    @patch("stride_target_eval.compare_replay")
    def test_first_token_does_not_prove_recovery(self,compare):
        compare.return_value = dict(full=dict(lost=[0]),child=dict(lost=[0,1],changed=[0,1]))
        report = dict(indexed=dict(ids=[0],lost=[0]),ordinal=dict(ids=[0]))
        banks = dict(parent=[[[1],[2]],[[4]]],child=[[[1],[3]],[[5]]])
        child = review(report,dict(tasks=[1,2]),banks,[[0,0,1,9]])["child"]
        self.assertEqual(child["first_token_restored"],[0])
        self.assertEqual(child["restored"],[])
        self.assertEqual(child["new_losses"],[1])
