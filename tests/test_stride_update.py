from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from stride_update import select
from stride_update_eval import chain,check_controls


class StrideUpdate(unittest.TestCase):
    def test_select(self):
        rows = [(i,j,False,[20,15]) for i in range(16) for j in range(6 if i%2 else 8)]
        scores = {k:(2 if k in (26,40,54) else 1,0,0) for k in range(112)}
        masks = select(rows,scores)
        self.assertEqual([(i,j) for i,m in enumerate(masks) for j,x in enumerate(m) if not x],[(3,4),(5,4),(7,4)])
        for changes in ({0:(2,0,0)},{26:(1,0,0)},{27:(2,0,0)},{10:(0,0,0)}):
            with self.assertRaises(ValueError):
                select(rows,{**scores,**changes})

    def test_ancestry(self):
        grades = {k:["wrong"]*144 for k in ("original","paired","parent","child")}
        extras = {k:[] for k in grades}
        grades["child"][:16] = ["pass"]*16
        grades["original"][60] = "pass"
        grades["paired"][99] = "pass"
        result = chain(grades,extras)
        self.assertTrue(result["parent"]["passed"])
        self.assertEqual(result["original"]["losses"],[60])
        self.assertEqual(result["paired"]["losses"],[99])
        del grades["paired"]
        with self.assertRaises(ValueError):
            chain(grades,extras)

    def test_exact_lines(self):
        self.assertEqual(check_controls([b"x"]*16,[b"y"]*16,["pass"]+["wrong"]*15),
                         dict(protected=1,changed=[0]))
        with self.assertRaises(ValueError):
            check_controls([],[],[])
