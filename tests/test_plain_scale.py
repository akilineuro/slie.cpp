from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from plain_last_scale import first
from plain_scale_eval import relative, target_row


class ScaleControl(unittest.TestCase):
    def test_prefix(self):
        self.assertIsNone(first({25:-1.,50:.09}))
        self.assertEqual(first({25:-.1,50:.1}),50)
        for scores in ({50:.5},{25:.2,50:.3},{25:float("inf")},{25:float("nan")},{25:True}):
            with self.assertRaises(ValueError):
                first(scores)

    @patch("plain_scale_eval.examples",side_effect=lambda:[[1,8,24,15]])
    def test_single_position(self,_):
        row = (3,4,True,[1,8,24,0])
        target_row([row])
        for invalid in ([],[row,row],[(3,5,True,row[-1])],[(3,4,True,[1,8,15,0])]):
            with self.assertRaises(ValueError):
                target_row(invalid)

    def test_delta_excludes_training(self):
        a,b = ["wrong"]*144,["wrong"]*144
        a[2] = a[99] = b[67] = "pass"
        b[99] = "unsupported"
        self.assertEqual(relative(dict(child=b,control=a),16),dict(gains=[67],losses=[99]))
        with self.assertRaises(ValueError):
            relative(dict(child=b,control=a),0)
