from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from first_scale import select


class FirstScaleTests(unittest.TestCase):
    def test_equal_counts_different_answers(self):
        wrong = ["pass"]*12+["wrong"]*4
        right = ["wrong"]*4+["pass"]*12
        required = list(range(4,16))
        self.assertIsNone(select({100:wrong},required))
        self.assertEqual(select({100:wrong,200:right},required),200)

    def test_grid_and_verdicts(self):
        row = ["pass"]*16
        for grid in ({200:row},{100:row,200:row},{100:row[:-1]},{100:row[:-1]+["pending"]}):
            with self.assertRaises(ValueError):
                select(grid,[0])
        with self.assertRaises(ValueError):
            select({100:row},[])
