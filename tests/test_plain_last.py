from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from plain_last_fit import advance
from plain_last_eval import losses


class TraceContinuation(unittest.TestCase):
    def setUp(self):
        self.rows = [(0,0,True,[1,7,17,0]),(0,1,True,[1,7,17,18,0]),(1,0,False,[1,9,11,0])]

    def test_only_unresolved_targets(self):
        payload,updated = advance(self.rows,[[0,1]])
        self.assertEqual(payload,b"keep-at-int4 1 1 7\nkeep-at-int4 1 1 9\nspan-at 1 2 7 17 18\n")
        self.assertEqual([row[2] for row in updated],[False,True,False])
        for failures in ([],[[0,0],[0,0]],[[0,2]]):
            with self.assertRaises(ValueError):
                advance(self.rows,failures)

    def test_inconsistent_trace(self):
        self.rows[1][-1][2] = 19
        with self.assertRaises(ValueError):
            advance(self.rows,[[0,1]])

    def test_only_selected_loss(self):
        rows = [(i,0,i==5,[]) for i in range(112)]
        t = {i:(1,10.,0.) for i in range(112)}
        t[5] = (2,1.,0.)
        data = dict(parent=t,child={**t,5:(1,.5,0.)})
        info = dict(targets="1",initial_nll="1",training_nll="0.5")
        self.assertEqual(losses(rows,data,info),dict(parent=1.,child=.5))
        with self.assertRaises(ValueError):
            losses(rows,data,dict(info,training_nll="0.4"))
