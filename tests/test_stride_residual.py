from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    import audit_residual as audit
    import audit_stride_retry as retry
    import stride_mixed as mixed
    from slie_cpp.slice_residual import classify
finally:
    sys.path.remove(str(ROOT/"experiments"))


class Residual(unittest.TestCase):
    def test_classification(self):
        a = lambda n,k: tuple(list(range(n))[:k])
        b = lambda n,k: tuple(range(k))
        good,bad = b" x[:k]\n",b" x[k:]\n"
        for raw,label,expected in [(good,bad,"keep"),(bad,good,"train"),(bad,bad,"abstain"),
                                   (bad,good+b"x","abstain"),(b" x[",good,"abstain"),
                                   (b" f()\n",good,"abstain")]:
            self.assertEqual(classify("x","k",raw,label,a,b),expected)
        for oracle in (a,lambda n,k:()):
            with self.assertRaises(ValueError):
                classify("x","k",good,good,a,oracle)

    def test_bursts(self):
        base = list(range(16))
        rows = [dict(start=i*10,end=i*10+5,traces=base[:(4,16)[i%2]]) for i in range(12)]
        fit = dict(start=56,end=120)
        self.assertEqual(audit.bursts(rows,fit,base)["16"]["during"]["n"],3)
        for bad in (dict(end=0),dict(traces=[])):
            with self.assertRaises((AssertionError,ValueError,RuntimeError)):
                audit.bursts([{**rows[0],**bad},*rows[1:]],fit,base)

    def test_disjoint_and_examples(self):
        rows = [*retry.tasks(),*mixed.tasks()]
        self.assertEqual(len({t[-1] for t in rows}),192)
        for task in rows:
            for n,k,answer in retry.examples(task):
                self.assertEqual(retry.reference(task,n,k),answer)
