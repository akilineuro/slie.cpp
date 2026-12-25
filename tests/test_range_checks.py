from pathlib import Path
import sys
from unittest import TestCase

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
try:
    from slie_cpp.range_checks import parse,verify
finally:
    sys.path.pop(0)


class RangeChecks(TestCase):
    def test_reference(self):
        for step in (2,3,6,9):
            head = lambda n,k:tuple(i for i in range(n) if i<k and i%step==0)
            drop = lambda n,k:tuple(i for i in range(n) if i>=k and (i-k)%step==0)
            for args,oracle in [(f"range(0, k, {step})",head),(f"range(k) if i % {step} == 0",head),
                                (f"range(k, len(xs), {step})",drop)]:
                line = f" [xs[i] for i in {args}]\n".encode()
                self.assertEqual(verify("xs","k",line,oracle,limit=64).status,"pass")
        self.assertEqual(verify("xs","k",b" [xs[i] for i in range(k, len(xs)) if i % 9 == 0]\n",
                                drop).witness,(2,1,(1,),()))
        self.assertEqual(parse("xs","k",b" [xs[j] for j in range(64) if j < len(xs)]\n")(2,0),(0,1))

    def test_runtime_failures(self):
        for loop in ("range(k, len(xs), 0)","range(1)","range(1) if i % 0 == 0"):
            result = verify("xs","k",f" [xs[i] for i in {loop}]\n".encode(),lambda n,k:())
            self.assertEqual(result.witness,(0,0,(),None))

    def test_restricted_domain(self):
        for code in ("xs[i] for i in other(k)","xs[i] for i in range(65)",
                     "xs[i] for i in range(True)","xs[j] for i in range(k)",
                     "xs[i] for i in range(k) if call(i)","xs[k] for k in range(k)",
                     "xs[i] for i in range(k) for j in range(k)","xs[i] for i in range(k,step=3)",
                     "xs[i] for i in range(k) if i % k == 0", "xs[i] for i in range(len(other))"):
            with self.assertRaises(ValueError):
                parse("xs","k",f" [{code}]\n".encode())
        line = b" [xs[i] for i in range(k)]\n"
        for left,right,raw in (("xs","k",line[:-1]),("xs","k",line+line),("xs","range",line),
                               ("xs","len",line),("xs","k",b" "*200+line)):
            with self.assertRaises(ValueError):
                parse(left,right,raw)
        with self.assertRaises(ValueError):
            parse("xs","k",line)(65,2)
        with self.assertRaises(ValueError):
            verify("xs","k",line,lambda n,k:(True,))
