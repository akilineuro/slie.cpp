import unittest
from unittest.mock import Mock
from slie_cpp.formula_checks import grid_verdict,checked_retry,verdict


class Grid(unittest.TestCase):
    cases = [(x,y,(x-y)**2) for x in range(-4,5,2) for y in range(5,20,3)]
    correct = b" a*a - 2*a*b + b*b\n"
    bad = b" a-b\n"

    def test_skip(self):
        for raw in (self.correct,b"a+b",b"call(a)\n",b"(a**2)**2*a\n"):
            fn = Mock()
            self.assertEqual(checked_retry("a","b",self.cases,raw,fn),raw)
            fn.assert_not_called()

    def test_retry(self):
        for result in (self.correct,b"a/b\n",self.bad,None):
            fn = Mock(return_value=result)
            chosen = checked_retry("a","b",self.cases,self.bad,fn)
            fn.assert_called_once_with()
            self.assertEqual(chosen,self.correct if result==self.correct else self.bad)

    def test_frozen_checks_and_line_boundary(self):
        cases = list(self.cases)
        def mutate():
            cases[:] = [(x,y,x*y) for x,y,z in cases]
            return b"a*b\n"
        self.assertEqual(checked_retry("a","b",cases,self.bad,mutate),self.bad)
        self.assertEqual(checked_retry("a","b",self.cases,self.bad,
                         lambda:self.correct+b"extra line\n"),self.correct)

    def test_collisions(self):
        forged = b"(a-b)**2 + (a+4)*(a+2)*a*(a-2)\n"
        self.assertEqual(verdict("a","b",self.cases[::15],forged),"pass")
        self.assertEqual(grid_verdict("a","b",self.cases,forged),"fail")
        self.assertEqual(grid_verdict("a","b",self.cases[::-1],self.correct),"pass")

    def test_noise(self):
        for i,(x,y,z) in enumerate(self.cases):
            for row in ((x,y,z+1),(x,y,False),(x,y,2**64),(),(x+1,y,z)):
                changed = self.cases.copy()
                changed[i] = row
                self.assertEqual(grid_verdict("a","b",changed,self.bad),"unknown")
        for cases in (None,self.cases[:-1],self.cases[:24]+self.cases[:1],
                      [(x,y,x*x*y) for x,y,z in self.cases],
                      [(x,y,x*y*y) for x,y,z in self.cases]):
            self.assertEqual(grid_verdict("a","b",cases,self.bad),"unknown")

    def test_second_source(self):
        from slie_cpp.formula_checks import corroborated_grid
        anchors = [(i,j,(i-j)**2) for i in range(3) for j in range(3-i)]
        self.assertTrue(corroborated_grid(self.cases,anchors[::-1]))
        for i,(x,y,z) in enumerate(anchors):
            bad = anchors.copy()
            bad[i] = (x,y,z+1)
            self.assertFalse(corroborated_grid(self.cases,bad))
        for bad in (None,anchors[:-1],anchors[:5]+anchors[:1],[(x,y,True) for x,y,z in anchors]):
            self.assertFalse(corroborated_grid(self.cases,bad))
        self.assertFalse(corroborated_grid([(x,y,(x-y)**2) for x in range(5)
                                            for y in range(5)],anchors))
        shifted = [(x,y,z+1) for x,y,z in self.cases]
        fn = Mock()
        self.assertEqual(checked_retry("a","b",shifted,self.bad,fn,witnesses=anchors),self.bad)
        fn.assert_not_called()
        self.assertEqual(checked_retry("a","b",self.cases,self.bad,
                                       lambda:self.correct,witnesses=anchors),self.correct)
