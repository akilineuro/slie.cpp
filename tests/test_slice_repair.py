from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_repair_fit import NEW,gate
from slie_cpp.slice_checks import parse,verify
from slie_cpp.slice_feedback import failures
from slie_cpp.slice_repair import repair


def trim(n,k):
    return tuple(range(k,n-k))


class FeedbackTests(unittest.TestCase):
    def test_actual_failures_only(self):
        raw=b" xs[k:-k]\nuser data"
        cases=failures("xs","k",raw,trim)
        self.assertEqual(len(cases),2)
        self.assertEqual((cases[0].length,cases[0].count),(1,0))
        for case in cases:
            self.assertNotEqual(case.observed,case.expected)
            self.assertEqual(case.expected,trim(case.length,case.count))
            self.assertNotIn("user data",case.describe("xs","k",contrast=True))
            self.assertNotIn("previous",case.describe("xs","k"))

    def test_zero_step(self):
        case=failures("xs","k",b" xs[::k]\n",trim)[0]
        self.assertIsNone(case.observed)
        self.assertIn("an error",case.describe("xs","k",contrast=True))

    def test_no_untrusted_source(self):
        for raw in (b" xs[k:len(xs)-k]\n",b" xs[k:-k]",b" f(xs)\n",b" xs[k:-k] # comment\n"):
            self.assertFalse(failures("xs","k",raw,trim))
            search=repair("xs","k",raw,trim)
            self.assertIsNone(search.line)
            self.assertEqual(search.tried,0)

    def test_bad_oracle_beyond_initial_failure(self):
        def bad(n,k):
            return () if not n else (n,)
        with self.assertRaises(ValueError):
            failures("xs","k",b" xs[::k]\n",bad)


class EditTests(unittest.TestCase):
    def test_new_counterexamples(self):
        result=repair("xs","k",b" xs[k:-k]\n",trim)
        self.assertEqual(result.line,b" xs[k:len(xs)-k]\n")
        self.assertGreater(result.examples,2)
        self.assertLess(result.screened,result.tried)
        self.assertEqual(verify("xs","k",result.line,trim,limit=64).status,"pass")

    def test_duplicate_and_private_lines(self):
        expected=lambda n,k:tuple(range(k))+tuple(range(n))
        result=repair("xs","k",b" xs[:k] + xs[k:]\nsecret",expected)
        self.assertEqual(result.line,b" xs[:k] + xs\n")
        self.assertEqual(parse("xs","k",result.line)(4,2),(0,1,0,1,2,3))

    def test_budget_and_exhaustion(self):
        result=repair("xs","k",b" xs[k:-k]\n",trim,budget=1)
        self.assertTrue(result.exhausted)
        self.assertEqual(result.tried,1)
        self.assertIsNone(result.line)
        for value in (-1,0,257,True,1.5):
            with self.assertRaises(ValueError):
                repair("xs","k",b" xs[k:-k]\n",trim,budget=value)

    def test_no_solution(self):
        result=repair("xs","k",b" xs\n",lambda n,k:tuple(reversed(range(k))))
        self.assertFalse(result.exhausted)
        self.assertIsNone(result.line)

    def test_new_operations(self):
        for name,_,a,b in NEW:
            for n in range(65):
                for k in range(n+1):
                    self.assertEqual(tuple(a(list(range(n)),k)),tuple(b(n,k)),name)

    def test_both_seeds_and_retention(self):
        row={"renamed":[0,1,["a"],[]],"unseen":[0,1,["b"],[]]}
        self.assertTrue(gate([row,row]))
        self.assertFalse(gate([row]))
        self.assertFalse(gate([row,dict(row,unseen=[1,1,[],[]])]))
        self.assertFalse(gate([row,dict(row,bits=[1,0,[],["c"]])]))


class TokenAuditTests(unittest.TestCase):
    def test_weighting_and_invalid_records(self):
        from experiments.slice_repair_scores import summarize
        targets=[("fit","a",[1],[2,3]),("fit","b",[4],[5])]
        rows=[[0,1,2,2,.5],[0,2,3,4,.75],[1,1,5,5,.25]]
        self.assertEqual(summarize(targets,rows)["fit"],dict(tokens=3,hits=2,nll=.5))
        for broken in (rows[:-1],rows[::-1],rows+rows,[[0,1,2,2,float("nan")],*rows[1:]]):
            with self.assertRaises(ValueError):
                summarize(targets,broken)
