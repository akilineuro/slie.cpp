from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from plain_risk import select
from plain_calibration_fit import protect


class PlainCalibration(unittest.TestCase):
    def test_replay_no_answer_or_wrong_suffix(self):
        parent = [[[9],[7],[4]],[[8],[4]]]
        child = [[[9],[1],[3]],[[6],[3]]]
        banks = dict(parent=parent,child=child)
        result = select(banks,dict(parent=["pass","pass"],child=["wrong","unsupported"]))
        self.assertEqual(result.positions,((0,1),(1,0)))
        rows = protect([[10,11],[12]],parent,result.positions)
        self.assertEqual(rows,b"keep-at-int4 2 3 10 11 9\nkeep-at-int4 1 1 12\n")

    def test_exclude_gains_and_existing_failures(self):
        banks = dict(parent=[[[1]],[[2]],[[3]]],child=[[[2]],[[3]],[[4]]])
        grades = dict(parent=["pass","wrong","unsupported"],child=["pass","pass","wrong"])
        self.assertTrue(select(banks,grades).stable)
        banks["parent"].pop()
        with self.assertRaises(ValueError):
            select(banks,grades)

    def test_invalid_position(self):
        for positions in ([],[(0,0),(0,0)],[(0,1)],[(0,-1)],[(1,0)]):
            with self.assertRaises(ValueError):
                protect([[1]],[[[4]]],positions)
