from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from plain_accumulate import replay_arms
from plain_crossed_eval import effects
from slie_cpp.replay_selection import Selection


class CrossedReplay(unittest.TestCase):
    def test_design(self):
        a,b = ((84,1),),((24,4),)
        first = Selection(a,(84,),a)
        self.assertEqual(replay_arms(first,Selection(b+a,(24,),b)),dict(both=b+a,second=b))
        for extra,combined in ((a,a+a),(b,a),((),a),(((84,2),),a+((84,2),))):
            with self.assertRaises(ValueError):
                replay_arms(first,Selection(combined,(),extra))

    def test_effects(self):
        banks = {k:["wrong"]*144 for k in ("plain","selected","second","both")}
        banks["both"][2] = "pass"
        banks["both"][17] = "pass"
        banks["selected"][20] = "pass"
        banks["plain"][21] = "pass"
        banks["second"][21] = "pass"
        self.assertEqual(effects(banks,16),{"0001":[17],"0100":[20],"1010":[21]})
        banks["second"][22] = "invalid"
        with self.assertRaises(ValueError):
            effects(banks,16)
        banks["second"].pop()
        with self.assertRaises(ValueError):
            effects(banks,16)
