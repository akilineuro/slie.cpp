from pathlib import Path
import sys
from unittest import TestCase

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
try:
    from slie_cpp.slice_bounds import exchange
finally:
    sys.path.pop(0)


def drop(n,k):
    return tuple(range(k,n,3))


def alternate(n,k):
    return tuple(i for i in range(n) if i>=k and (i-k)%3==0)


class SliceBounds(TestCase):
    def test_swaps(self):
        self.assertEqual(exchange("xs","k",b" xs[:k:3]\n",drop,alternate),b" xs[k::3]\n")
        head = lambda n,k:tuple(range(0,k,3))
        self.assertEqual(exchange("xs","k",b" xs[k::3]\n",head,
                         lambda n,k:tuple(range(n))[:k:3]),b" xs[:k:3]\n")
        self.assertEqual(exchange("xs","k",b" xs[len(xs)-k:k:3]\n",
                         lambda n,k:tuple(range(k,n-k,3)),
                         lambda n,k:tuple(range(n))[k:n-k:3]),b" xs[k:len(xs) - k:3]\n")

    def test_abstain(self):
        for line in (b" xs[k::3]\n",b" xs[:k:2]\n",b" xs[::3]\n",b" xs\n",
                     b" xs[:k:3]",b" xs[:k:3]\nprivate\n",b" ev(xs)\n",b" xs[:k:3] # bad\n"):
            self.assertIsNone(exchange("xs","k",line,drop,alternate))

    def test_disagreement(self):
        with self.assertRaises(ValueError):
            exchange("xs","k",b" xs[:k:3]\n",drop,lambda n,k:tuple(range(0,k,3)))
        # The first failure agrees. Only the candidate reveals disagreement.
        with self.assertRaises(ValueError):
            exchange("xs","k",b" xs[:k:3]\n",drop,lambda n,k:drop(n,k) if n<64 else ())
