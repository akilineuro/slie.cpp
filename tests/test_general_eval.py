import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments'))
from general_eval import panel, score


class GeneralAssessment(unittest.TestCase):
    def test_balance_and_reversal(self):
        rows = list(panel())
        self.assertEqual(len(rows), 140)
        self.assertEqual(len(set(r[3] for r in rows)), 140)
        for i in range(0,96,2):
            a,b = rows[i:i+2]
            self.assertEqual(a[:3], b[:3])
            self.assertEqual((a[-1],b[-1]),('A','B'))
            q,x,y,s = a[3].splitlines()
            self.assertEqual(b[3].splitlines(), [q,'A. '+y[3:],'B. '+x[3:],s])
        self.assertEqual(len({r[1] for r in rows[:96]}),8)

    def test_score(self):
        for k,f,_,_,answer in panel():
            self.assertTrue(score(k,f,answer.split('|')[0],answer))
            self.assertFalse(score(k,f,'',answer))
        self.assertFalse(score('choice','logic','A or B','A'))
        self.assertFalse(score('short','code','hi','HI'))
        self.assertTrue(score('short','science','CO2.','carbon dioxide|CO2'))
        self.assertTrue(score('source','code',' items[ 0 ]\n\n','items[0]'))
        self.assertFalse(score('source','code','items[0] or func()','items[0]'))
