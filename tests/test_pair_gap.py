import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from pair_gap_eval import penalty


class PairGap(unittest.TestCase):
    def test_common_preference(self):
        # The contrast is fixed. Either shared preference incurs the same cost.
        self.assertAlmostEqual(penalty(4,0),penalty(0,-4))
        self.assertLess(penalty(2,-2),penalty(4,0))
        self.assertAlmostEqual(penalty(2,-2),2*math.log(2))

    def test_contrast_direction(self):
        self.assertLess(penalty(3,-3),penalty(1,-1))
        self.assertLess(penalty(1,-1),penalty(-1,1))
        self.assertTrue(math.isfinite(penalty(-10000,10000)))
        self.assertEqual(penalty(10000,-10000),0)
        for value in (math.inf,-math.inf,math.nan):
            with self.assertRaises(ValueError):
                penalty(0,value)
