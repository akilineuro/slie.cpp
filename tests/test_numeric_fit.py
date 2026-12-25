from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    import numeric_fit
    import numeric_transfer
finally:
    sys.path.remove(str(ROOT/"experiments"))


class NumericFit(TestCase):
    def test_target_prefixes(self):
        ids = [1,2,3]
        a,b = numeric_fit.targets(ids,ids+[7,4,9,6],[7,5,8],9)
        self.assertEqual(a,["fit",4,*ids,7])
        self.assertEqual(b,["fit",9,*ids,7,4])
        a,b = numeric_fit.targets(ids,ids+[4,9],[4,5],9)
        self.assertEqual(a,b)
        for bad in ([7,4,6],[7,9,9,6]):
            with self.assertRaises(ValueError):
                numeric_fit.targets(ids,ids+bad,[8],9)

    def test_holdout(self):
        rows = list(numeric_fit.held())
        self.assertEqual(len({t[-1] for t in rows}),64)
        self.assertEqual({t[1] for t in rows[:32]},{3,5,7,9})
        self.assertEqual({t[1] for t in rows[32:]},{2,4,6,8})
        for _,step,_,_,prompt in rows:
            self.assertIn(f"0, {step}, {2*step}, {3*step}, ...",prompt)
        self.assertEqual([i for a,b in numeric_transfer.PANELS.values() for i in range(a,b)],list(range(240)))
