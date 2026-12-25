from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.scope_checks import contrast


class ScopeTest(unittest.TestCase):
    a = (0,4,"x","y")
    b = (2,4,"x","y")

    def test_equivalent(self):
        result = contrast(self.a,self.b,b" x * 4 + 4*y\n",b" y + 4*x\n")
        self.assertTrue(result.both)
        self.assertFalse(result.whole_as_term or result.term_as_whole)

    def test_swapped_continuations(self):
        r = contrast(self.a,self.b,b" * 4)\n",b") * 4\n",prefix=b" (y + x")
        self.assertTrue(r.whole_as_term and r.term_as_whole)
        self.assertEqual((r.whole,r.term),("wrong","wrong"))

    def test_subtraction(self):
        a,b = (1,7,"x","y"),(3,7,"x","y")
        self.assertTrue(contrast(a,b,b")*7\n",b"*7)\n",prefix=b" (x-y").both)
        r = contrast(a,b,b" (x+y)*7\n",b" (x-y)*7\n")
        self.assertFalse(r.whole_as_term)
        self.assertTrue(r.term_as_whole)

    def test_unproved(self):
        r = contrast(self.a,self.b,b" x / 4\n",b" x + y")
        self.assertEqual((r.whole,r.term),("unsupported","unsupported"))
        self.assertFalse(r.whole_as_term or r.term_as_whole)
        self.assertEqual(contrast(self.a,self.b,b" "*257,b"\n").whole,"unsupported")

    def test_reject_unmatched(self):
        for a,b in ((self.b,self.a),(self.a,(2,4,"y","x")),(self.a,(2,5,"x","y")),
                    ((0,1,"x","y"),(2,1,"x","y")),((False,4,"x","y"),self.b)):
            with self.assertRaises(ValueError):
                contrast(a,b,b"\n",b"\n")
        for prefix in (b"\n",b"\xff",""):
            with self.assertRaises(ValueError):
                contrast(self.a,self.b,b"\n",b"\n",prefix=prefix)
