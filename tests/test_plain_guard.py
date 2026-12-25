from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from plain_guard_refit import add_replay
from plain_guard_eval import compare_versions, compare_lines


class GuardedRepair(unittest.TestCase):
    def test_replay_only(self):
        old = b"keep-at-int4 1 1 5\n"
        extra = b"keep-at-int4 1 2 7 8\n"
        train = b"span-at 1 1 6 7\nspan-at 2 2 6 5 4\n"
        self.assertEqual(add_replay(old+train,extra),old+extra+train)
        for row in (old,extra*2,train,b"",extra[:-1]):
            with self.assertRaises(ValueError):
                add_replay(old+train,row)

    def test_control_is_not_an_ancestor(self):
        grades = {k:["wrong"]*144 for k in ("original","parent","control","child")}
        grades["original"][17] = grades["parent"][17] = grades["child"][17] = "pass"
        grades["control"][18] = grades["control"][1] = "pass"
        extras = {k:[] for k in grades}
        lines = {k:[b"ok"]*144 for k in grades}
        lines["child"][17] = b"alternative"
        grade = lambda *_:(grades,extras,lines)
        *_,history,changed,delta = compare_lines(grade,{"tasks":[0]*144},{},("original","parent"),"control")
        self.assertTrue(history.passed)
        self.assertEqual(changed["parent"],[17])
        self.assertEqual(delta,dict(gains=[17],losses=[18]))
        for keys in ((),("child",),("parent","parent")):
            with self.assertRaises(ValueError):
                compare_versions(grades,extras,keys,16)

    def test_supplemental_loss(self):
        grades = {k:["wrong"]*128 for k in ("original","parent","child")}
        grades["original"][3] = "unsupported"
        result = compare_versions(grades,dict(original=[3],parent=[],child=[]),("original","parent"),0)
        self.assertFalse(result.passed)
        self.assertEqual(result.supplemental_losses,(3,))
