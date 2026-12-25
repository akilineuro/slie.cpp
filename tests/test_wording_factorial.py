from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments"),str(ROOT/"python")]
try:
    from wording_factorial import prior,variant
    from wording_archive import matches
    from audit_wording import summarize,effects
    from audit_boundary import evaluate,groups,fit
finally:
    del sys.path[:3]


class Wording(TestCase):
    def test_minimal_changes(self):
        task = list(prior.tasks())[1]
        rows = [variant(task,i) for i in range(8)]
        self.assertEqual(rows[0],task)
        self.assertEqual(len({t[-1] for t in rows}),8)
        for i in range(8):
            self.assertEqual(rows[i][:4],task[:4])
            self.assertEqual("Skip" in rows[i][-1],bool(i&1))
            self.assertEqual("values from" in rows[i][-1],bool(i&2))
            self.assertEqual("take offsets" in rows[i][-1],bool(i&4))
        with self.assertRaises(ValueError):
            variant(task,8)

    def test_direction(self):
        panels = [["pass","wrong"]*32 if i&1 else ["wrong","pass"]*32 for i in range(8)]
        result = effects(panels)
        self.assertEqual(result["verb"]["head"]["gain"],128)
        self.assertEqual(result["verb"]["drop"]["loss"],128)
        self.assertEqual(result["preposition"]["drop"]["kept"],64)
        self.assertEqual(summarize(panels[0])["pairs"],0)
        with self.assertRaises(ValueError):
            effects(panels[:-1])

    def test_disjoint_groups(self):
        rows = groups([])
        ids = [i for group in rows.values() for i in group]
        self.assertEqual(sorted(ids),list(range(672)))
        self.assertEqual(len(rows["fit"]),16)
        self.assertEqual(len({t[-1] for t in fit.probes()}),80)

    def test_target_boundary(self):
        t = ["drop",2,"stream","limit",""]
        vocab = {i:(False,p) for i,p in enumerate((b" stream",b"[",b"limit",b"::",b"2",b"]\n"))}
        self.assertEqual(fit.decisions(t,[42],[42,*vocab],vocab),
            [["fit",i,42,*range(i)] for i in (1,2,3,4)])
        with self.assertRaises(ValueError):
            fit.decisions(t,[42],[42,0,1,3,4,5],vocab)

    def test_regression_veto(self):
        parent = ["wrong"]*672
        parent[200] = "pass"
        child = parent.copy()
        child[:2] = ["pass"]*2
        def passed():
            return evaluate(dict(contrast=parent,boundary=child),[56])["passed"]
        self.assertFalse(passed())
        child[32:34] = ["pass"]*2
        self.assertTrue(passed())
        child[200] = "unsupported"
        self.assertFalse(passed())


class FrozenPlans(TestCase):
    def test_only_module_name_may_change(self):
        path = ROOT/"experiments"/"wording_factorial.py"
        now = dict(inputs={str(path):"abc"},tasks=[1])
        old = dict(inputs={str(path.with_name("wording.py")):"abc"},tasks=[1])
        self.assertTrue(matches(now,old,path))
        self.assertTrue(matches(now,now,path))
        self.assertFalse(matches(now,dict(old,tasks=[2]),path))
        self.assertFalse(matches(dict(now,inputs={str(path):"changed"}),old,path))
