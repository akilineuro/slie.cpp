from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments"),str(ROOT/"python")]
try:
    from full_line_fit import protect,fresh
    from audit_full_line import compare
finally:
    del sys.path[:3]


class CompleteReplay(TestCase):
    def test_decisions_include_first_and_last(self):
        prompt = [1]*2049
        for fmt in ("fp32","int8","int4"):
            for count in (1,6,32):
                tokens = list(range(2,2+count))
                row = protect(fmt,prompt,tokens)
                self.assertEqual(row[:2],["keep-"+fmt,2049])
                self.assertEqual(row[2:],prompt+tokens[:-1])
                self.assertEqual(len(row)-1-row[1],count)
        for fmt,n,tokens in (("x",2049,[1]),("int8",2048,[1]),("fp32",2049,[]),("int4",2049,[1]*33)):
            with self.assertRaises(ValueError):
                protect(fmt,prompt[:n],tokens)

    def test_minimal_wording_change(self):
        items = list(fresh())
        self.assertEqual(len({t[-1] for t in items}),128)
        for a,b in zip(items[:64],items[64:],strict=True):
            self.assertEqual(a[:4],b[:4])
            self.assertEqual(a[-1].replace("Keep","Retain").replace("Remove","Skip"),b[-1])
            self.assertIn(f"0, {a[1]}, {a[1]*2}, ...",b[-1])

    def test_fail_closed(self):
        spec = dict(selected=list(range(0,46,2)))
        parent = ["wrong"]*1056
        child = parent.copy()
        child[928:930] = ["pass"]*2
        self.assertFalse(compare(spec,parent,child)["passed"])
        child[992:994] = ["pass"]*2
        self.assertTrue(compare(spec,parent,child)["passed"])
        for index in (0,127,128,129,192,863,927,980,1055):
            old = parent.copy()
            old[index] = "pass"
            self.assertFalse(compare(spec,old,child)["passed"])
        with self.assertRaises(ValueError):
            compare(spec,parent[:-1],child)
