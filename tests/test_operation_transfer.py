from pathlib import Path
from unittest import TestCase
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    from operation_transfer import fit,groups,gate,PANELS,MODES
finally:
    sys.path.remove(str(ROOT/"experiments"))


class OperationTransfer(TestCase):
    def test_equal_replay(self):
        def guard(n):
            return b"keep-fp32 1 1"+b" 2"*(n-1)+b"\n"
        guards = [guard(5)]*6
        fits = b"fit 5 1 2\n"*64
        body = guard(6)*2+guard(8)*6+fits
        self.assertEqual(fit.swap(body,guards),guard(6)+3*guard(8)+6*guard(5)+fits)
        for bad in (guards[:-1],guards+[guard(5)],guards[:-1]+[guard(6)]):
            with self.assertRaises(ValueError):
                fit.swap(body,bad)
        with self.assertRaises(ValueError):
            fit.swap(body.replace(b"fit ",b"keep-fp32 "),guards)

    def test_panels(self):
        tasks = list(fit.held())
        self.assertEqual(len(set(t[-1] for t in tasks)),64)
        ids = groups([None]*272+tasks,[2,6,18,22,26,30])
        self.assertEqual(ids["protected"],[242,246,258,262,266,270])
        self.assertEqual([i for k in PANELS for i in ids[k]],list(range(336)))
        for mode in MODES:
            self.assertCountEqual([tasks[i-272][1] for i in ids["unseen_"+mode]],list(range(2,10))*2)
        tasks[0][0] = "drop"
        with self.assertRaises(ValueError):
            groups([None]*272+tasks,[])

    def test_losses_veto_gains(self):
        rows = {k:{"guarded":{"gains":[],"losses":[]}} for k in (*PANELS,"unseen_head")}
        self.assertFalse(gate(rows,"guarded"))
        rows["unseen_head"]["guarded"]["gains"] = [1,2,3]
        self.assertTrue(gate(rows,"guarded"))
        for panel in PANELS:
            rows[panel]["guarded"]["losses"] = [0]
            self.assertFalse(gate(rows,"guarded"))
            rows[panel]["guarded"]["losses"] = []

    def test_near_variants(self):
        folder = str(ROOT/"experiments")
        sys.path.insert(0,folder)
        try:
            from operation_near import variants
        finally:
            sys.path.remove(folder)
        original = [t for t in fit.previous.fresh() if t[0] in ("head","drop")]
        near = list(variants())
        self.assertEqual(len({t[-1] for t in near+original+list(fit.held())}),112)
        for before,name,condition in zip(original,near[:16],near[16:],strict=True):
            self.assertEqual(before[:-1],name[:-1])
            self.assertEqual(before[:-1],condition[:-1])
            self.assertEqual(before[-1],name[-1].replace("def downsample(","def thin("))
            self.assertEqual(before[-1],condition[-1].replace("Given 0 <=","Assume 0 <="))
