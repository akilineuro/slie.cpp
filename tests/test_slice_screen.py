from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.slice_screen import screen, replacement


class Screen(unittest.TestCase):
    basic = ((5,2,(0,1,2)),)
    edges = basic+((3,0,(0,1,2)),)
    good = b" xs[:len(xs)-k]\nextra"
    tricky = b" xs[:-k]\n"

    def test_zero(self):
        self.assertEqual(screen("xs","k",self.tricky,self.basic),"match")
        self.assertEqual(screen("xs","k",self.tricky,self.edges),"wrong")
        self.assertEqual(screen("xs","k",b" xs[::k]\n",self.edges),"wrong")
        self.assertEqual(screen("xs","k",b" xs[:k]",self.edges),"unsupported")

    def test_conservative(self):
        self.assertEqual(replacement("xs","k",self.tricky,self.good,self.edges),self.good[:-5])
        for a,b in ((self.good,self.tricky),(b" other\n",self.good),(self.tricky,b" f()\n"),
                    (self.tricky,self.tricky)):
            self.assertIsNone(replacement("xs","k",a,b,self.edges))

    def test_invalid(self):
        for bad in ((),[],self.basic*2,((True,0,()),),((2,3,()),),((1,0,(1,)),),
                    ((2,0,(False,)),),((65,1,()),),((1,1),),((1,1,(0,)*1025),)):
            with self.assertRaises(ValueError):
                screen("xs","k",self.good,bad)
