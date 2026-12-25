import unittest
from experiments.formula_trial import VISIBLE,tasks
from experiments.analyze_formula import exact
from experiments.formula_search import repair,matches,library
from experiments.formula_collisions import audit
from slie_cpp.formula_checks import verdict,select


class Formula(unittest.TestCase):
    cases = ((2,3,1),(5,-2,49))

    def test_grammar(self):
        for line in (b"(a-b)**2\n",b" a*a - 2*a*b + b*b\n",b"(-(b-a))**2\n"):
            self.assertEqual(verdict("a","b",self.cases,line),"pass")
            self.assertTrue(exact("a","b",(0,0,0,1,-2,1),line))
        for line in (b"a*b",b"a/2\n",b"1.5\n",b"True\n",b"a**b\n",b"abs(a)\n",
                     b"a+a #ignore\n",b"a**999\n",b"a*b*b*b*b\n",b"(2**2)**2\n",
                     b"a + c\n",b"a\xff\n",b"1"*129+b"\n",b"a.b\n",b"()\n"):
            self.assertEqual(verdict("a","b",self.cases,line),"unknown")

    def test_unknown(self):
        for cases in ((),None,((1,1,0),(1,1,1)),((True,2,1),(2,3,1)),((2,3,1),(5,2,2**64))):
            self.assertEqual(verdict("a","b",cases,b"a*b\n"),"unknown")
        for a,b in (("a","a"),("a","def"),("b","1x")):
            self.assertEqual(verdict(a,b,self.cases,b"a*b\n"),"unknown")

    def test_selection(self):
        candidate = b"(a-b)**2\n"
        for line in (candidate,b"abs(a)\n"):
            self.assertEqual(select("a","b",self.cases,line,b"a*b\n"),line)
        self.assertEqual(select("a","b",self.cases,b"a*b\n",candidate),candidate)
        fake = b"(a-b)**2 + (a-2)*(a-5)\n"
        self.assertEqual(verdict("a","b",self.cases,fake),"pass")
        self.assertFalse(exact("a","b",(0,0,0,1,-2,1),fake))

    def test_search(self):
        self.assertEqual(len(list(tasks())),36)
        cases = ((0,0,0),(1,1,2))
        self.assertGreater(len(matches(cases)),1)
        self.assertEqual(repair("x","y",cases,b"x*y\n"),b"x*y\n")
        for _,coeff,cases,base,_ in tasks():
            a,b = base[2:4]
            raw = repair(a,b,cases,b"999\n")
            if raw!=b"999\n":
                self.assertTrue(exact(a,b,coeff,raw))
        self.assertEqual(len(library()),1015)

    def test_exhaustive(self):
        stats = audit(VISIBLE)
        self.assertEqual(stats["false_shortest"],46)
        self.assertEqual(sum(stats[k] for k in ("unique","extra_correct","false_shortest","tied")),1015)
        self.assertEqual(audit(((3,7),(13,5)))["unique"],1015)
