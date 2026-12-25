from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments"),str(ROOT/"python")]
try:
    from witness_fit import held,protect,targets
    from audit_witness import summary
    from opening_guard import shift
    from opening_strength import choose,GRID
    from audit_opening import score
    from witness_diagnostics import location
finally:
    del sys.path[:3]


class WitnessFit(TestCase):
    def test_replay_position(self):
        self.assertEqual(protect([10,11],[12,13,14],2),["keep-fp32",3,10,11,12,13])
        with self.assertRaises(ValueError):
            protect([10],[12,13],2)

    def test_two_targets(self):
        self.assertEqual(targets([10],[10,11,12,13,14],[11,16,12],13),
                         [["fit",12,10,11],["fit",13,10,11,12]])
        self.assertEqual(targets([10],[10,11,12,13,14],[11,12,16],13),
                         [["fit",13,10,11,12]])
        with self.assertRaises(ValueError):
            targets([10],[11,12,13],[10,11],12)
        with self.assertRaises(ValueError):
            targets([10],[10,11,12,13],[11,12,13],12)

    def test_test_set(self):
        panel = list(held())
        self.assertEqual(len({t[-1] for t in panel}),128)
        for a,b in zip(panel[::2],panel[1::2]):
            self.assertEqual(a[1:4],b[1:4])
            self.assertEqual(a[-1].replace("Keep","Remove"),b[-1])
        self.assertFalse({t[3] for t in panel[:64]} & {t[3] for t in panel[64:]})

    def test_strict_gate(self):
        spec = dict(selected=list(range(1,46,2)),protected=[336])
        before = ["wrong"]*864
        after = before.copy()
        after[:2] = ["pass"]*2
        self.assertFalse(summary(spec,before,after)["passed"])
        after[64:66] = ["pass"]*2
        self.assertTrue(summary(spec,before,after)["passed"])
        for index in (5,77,128,191,336,863):
            parent = before.copy()
            parent[index] = "pass"
            self.assertFalse(summary(spec,parent,after)["passed"])
        spec["selected"][1] = 0
        with self.assertRaises(ValueError):
            summary(spec,before,after)


class OpeningGuard(TestCase):
    def test_shift_preserves_both_budgets(self):
        prefix = b"keep-fp32 3 10 11 12\n"*14
        tail = b"fit 16 10 11 12\n"*46
        rows = b"keep-fp32 4 10 11 12 4269 25\n"*23
        self.assertEqual(shift(prefix+rows+tail),prefix+b"keep-fp32 3 10 11 12 4269\n"*23+tail)
        with self.assertRaises(ValueError):
            shift(prefix+rows.replace(b"4269",b"10",1)+tail)
        with self.assertRaises(ValueError):
            shift(prefix+rows+tail.split(b"\n",1)[1])

    def test_confirmed_generalization(self):
        spec = dict(selected=list(range(1,46,2)),protected=[336])
        a = ["wrong"]*928
        b = a.copy()
        b[864:866] = ["pass"]*2
        self.assertFalse(score(spec,a,b)["passed"])
        b[896:898] = ["pass"]*2
        self.assertTrue(score(spec,a,b)["passed"])
        for j in (336,863,890,927):
            control = a.copy()
            control[j] = "pass"
            self.assertFalse(score(spec,control,b)["passed"])

    def test_earliest_change(self):
        self.assertEqual(location([1,2],[2,1],2),"before")
        self.assertEqual(location([1,2,3],[1,2,4],2),"inside")
        self.assertEqual(location([1,2,3,4],[1,2,3,5],2),"after")
        self.assertEqual(location([1,2],[1,2],2),"same")
        with self.assertRaises(ValueError):
            location([1,2],[1],2)

    def test_strength_rejects_any_loss(self):
        stats = {fmt:{k:dict(losses=[],pair_delta=1) for k in GRID} for fmt in ("fp32","int8","int4")}
        self.assertEqual(choose(stats),125)
        stats["int8"][125]["losses"] = [1]
        self.assertEqual(choose(stats),250)
        for fmt in stats:
            stats[fmt][500]["pair_delta"] = 3
        self.assertEqual(choose(stats),500)
        for k in GRID:
            stats["int4"][k]["pair_delta"] = 0
        self.assertIsNone(choose(stats))
