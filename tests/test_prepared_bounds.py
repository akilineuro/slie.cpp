from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments"),str(ROOT/"python")]
try:
    from slie_cpp.slice_bounds import exchange,prepare
    from audit_bounds_load import inspect_row,OTHERS
finally:
    del sys.path[:3]


def skip(n,k):
    return tuple(range(k,n,3))


class PreparedBounds(TestCase):
    def test_frozen_cases(self):
        calls = []
        def alternate(n,k):
            calls.append((n,k))
            return tuple(range(n))[k::3]
        fast = prepare(skip,alternate)
        self.assertEqual(fast("xs","k",b" xs[:k:3]\n"),b" xs[k::3]\n")
        self.assertEqual(fast("x","count",b" x[:count:3]\n"),b" x[count::3]\n")
        self.assertEqual(calls,[(n,k) for n in range(65) for k in range(n+1)])

    def test_invalid_and_late_disagreement(self):
        for answer in ((True,),[0],(64,),tuple([1]*1025)):
            for order in (True,False):
                invalid = lambda n,k:answer if n==k==64 else skip(n,k)
                with self.assertRaises(ValueError):
                    prepare(invalid,skip) if order else prepare(skip,invalid)
        with self.assertRaisesRegex(ValueError,"inconsistent"):
            prepare(skip,lambda n,k:(1,) if n==k==64 else skip(n,k))

    def test_reject_malformed_wrong_and_correct(self):
        fast = prepare(skip,skip)
        for line in (b" xs[k::3]\n",b" xs[:k:2]\n",b" xs[:k:3]",b" xs[:k:3]\nx\n",
                     b" xs[:k:k%0]\n",b" xs[::0]\n",b" xs[::3]\n",b" xs.pop()\n",
                     b" xs[:k:3] #\n",None,b" xs[:k:3]"+b" "*192+b"\n"):
            self.assertIsNone(fast("xs","k",line))

    def test_last_case_required(self):
        def changed(n,k):
            return (0,) if n==k==64 else skip(n,k)
        self.assertIsNone(prepare(changed,changed)("xs","k",b" xs[:k:3]\n"))

    def test_two_rules_do_not_share_results(self):
        head = lambda n,k:tuple(range(0,k,3))
        first,last = prepare(head,head),prepare(skip,skip)
        for raw in (b" xs[:k:3]\n",b" xs[k::3]\n"):
            for checker,rule in ((first,head),(last,skip),(first,head)):
                self.assertEqual(checker("xs","k",raw),exchange("xs","k",raw,rule,rule))


class TraceAudit(TestCase):
    def record(self):
        spec = dict(lengths=[2050]*(max(OTHERS)+1))
        def event(t,stop=None):
            return [1,"0a",stop,2048,2050,t]
        rows = [[event(10)],[event(10),event(90,"stop")],[event(9),event(60,"stop")]]
        return dict(index=0,rows=rows,counts=[1,1,1],work=8,ns=50),spec

    def test_gap(self):
        self.assertEqual(inspect_row(*self.record())[1],80/1e6)

    def test_drift(self):
        for key,value in (("counts",[1,2,1]),("work",7),("ns",51)):
            data,spec = self.record()
            data[key] = value
            with self.assertRaises(ValueError):
                inspect_row(data,spec)
