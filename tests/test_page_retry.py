from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    from page_retry import retained
    from closing_fit import replace_target, fresh
    from closing_transfer import PANELS
finally:
    sys.path.remove(str(ROOT/"experiments"))


class PageRetry(TestCase):
    def test_boundaries(self):
        for prefix in (0,3,64,79,2048):
            for n in range(prefix+1,prefix+201):
                keep = retained(n,prefix)
                self.assertTrue(prefix<=keep<n and n-keep<=64)
                self.assertTrue(keep==prefix or keep%64==0)
                self.assertEqual(keep,max(prefix,((n-1)>>6)<<6))
        with self.assertRaises(ValueError):
            retained(3,3)

    def test_closing_target(self):
        row = b"fit 17 1 2 3\n"
        self.assertEqual(replace_target(row,[1,2,3,17,42],42),b"fit 42 1 2 3 17\n")
        for labels in ([1,2,3,17,43],[1,2,17,42],[1,2,3,19,42]):
            with self.assertRaises(ValueError):
                replace_target(row,labels,42)

    def test_coverage(self):
        self.assertEqual(len(set(t[-1] for t in fresh())),32)
        self.assertEqual([i for lo,hi in PANELS.values() for i in range(lo,hi)],list(range(272)))
