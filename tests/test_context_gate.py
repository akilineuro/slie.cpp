from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.context_gate import ContextGate


class GateTests(unittest.TestCase):
    def setUp(self):
        self.ids=dict(model="a"*64,parent="b"*64,child="c"*64,view="prompt",scope="trial")

    def test_radius_and_binding(self):
        positive=[[1,0],[-1,0]]
        negative=[[0,1],[0,-1]]
        for fraction in (.5,1.):
            gate=ContextGate.calibrate(positive,negative,**self.ids,fraction=fraction)
            for x in positive+[[100,1],[-100,1]]:
                self.assertTrue(gate.accepts(x,**self.ids))
            for x in negative:
                self.assertFalse(gate.accepts(x,**self.ids))
            self.assertEqual(gate.accepts([1,1],**self.ids),fraction==1.)
            for key in self.ids:
                self.assertFalse(gate.accepts([1,0],**(self.ids|{key:"d"*64})))
            with self.assertRaises(ValueError):
                gate.accepts([1],**self.ids)
            self.assertNotIn("_centers",repr(gate))

    def test_no_overlap_or_bad_inputs(self):
        a,b=[[1,0]],[[0,1]]
        for p,n in [(a,[[2,0]]),(a,[]),([],b),(a*65,b),(a,b*257),(a,[[0,1,0]]),
                    ([[True,0]],b),([[0,0]],b),([[float("nan"),1]],b),([[0]*8193],b)]:
            with self.assertRaises(ValueError):
                ContextGate.calibrate(p,n,**self.ids)
        for arg in [dict(scope=""),dict(parent=self.ids["child"]),dict(view="answer"),
                    dict(model="bad"),dict(fraction=True),dict(fraction=0),dict(fraction=1.1)]:
            with self.assertRaises(ValueError):
                ContextGate.calibrate(a,b,**(self.ids|arg))
