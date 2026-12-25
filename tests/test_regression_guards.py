from repair_fixture import TokenFixture
from dataclasses import replace
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments"),str(ROOT/"python")]
try:
    from regression_guard_fit import decision,fresh
    from audit_regression_guard import evaluate,first_change
    from slie_cpp.deployment import (Deployment,LearningWorker,Repair,_down_payload,
                                     _metal_replay_counts,_replay_windows)
finally:
    del sys.path[:3]


class ReplaySelections(TestCase):
    def setUp(self):
        self.fit = Repair("demo",1e10,2,(4,5,6),True,True,True,True)
        self.keep = replace(self.fit,ids=(4,7,8,9,10),replay_only=True)

    def test_format_expansion_after_window(self):
        selected = _replay_windows([self.keep],((2,3),))
        tags = (("int4","fp32"),)
        self.assertEqual(_metal_replay_counts(selected,tags),dict(metal_int4_rows=2,metal_fp32_rows=2))
        self.assertEqual(_down_payload([self.fit],selected,metal_replay=tags),
                         b"keep-int4 3 4 7 8 9\nkeep-fp32 3 4 7 8 9\nfit 6 4 5\n")
        self.assertEqual(self.keep.ids,(4,7,8,9,10))

    def test_invalid_format_groups(self):
        for entry in ((),["int8"],("fp32","fp32"),("bad",),("int4",False),(("int8",),),("int4","int8\n")):
            with self.assertRaises(ValueError):
                _down_payload([self.fit],[self.keep],metal_replay=(entry,))

    def test_expanded_cost(self):
        for n,extended in ((22,False),(171,True)):
            record = replace(self.keep,ids=(4,7)+(8,)*n)
            with self.assertRaises(ValueError):
                _down_payload([self.fit],[record],share_prefix=True,extended_replay=extended,
                              metal_replay=(("int4","fp32","bf16"),))

    def test_single_source_and_permission(self):
        d = Deployment(TokenFixture(),"demo",mode="manual")
        k,g = d.collect(self.fit),d.collect(self.keep)
        formats = (("fp32","int4"),)
        with patch("slie_cpp.deployment.subprocess.Popen") as start:
            with self.assertRaises(PermissionError):
                d.fit_final_down("unused","unused","unused",[k],replay_keys=(g,),metal_replay=formats)
            with self.assertRaises(ValueError):
                d.fit_final_down("unused","unused","unused",[k],replay_keys=(g,g),
                                 metal_replay=formats*2,requested=True)
            start.assert_not_called()

    def test_worker_preserves_key(self):
        d = Deployment(TokenFixture(),"demo",mode="assisted")
        g = d.collect(self.keep)
        tags = (("int4","int8","fp32"),)
        worker = LearningWorker(d,"unused","unused",".",lambda _:None,replay_keys=(g,),
                                final_down_seed=42,metal_replay=tags)
        with patch.object(d,"fit_final_down",side_effect=OSError("test")) as fit:
            with self.assertRaises(OSError):
                worker.on_verified(self.fit)
            self.assertEqual(fit.call_args.kwargs["replay_keys"],(g,))
            self.assertEqual(fit.call_args.kwargs["metal_replay"],tags)


class GuardTrial(TestCase):
    def test_first_difference(self):
        a,b = [2,3,4],[2,3,5]
        self.assertEqual(decision("fp32",[1],a,b,3),["keep-fp32",3,1,2,3])
        self.assertEqual(first_change([[i] for i in a],[[i] for i in b]),3)
        for pos in (False,0,1,2,4):
            with self.assertRaises(ValueError):
                decision("fp32",[1],a,b,pos)
        with self.assertRaises(ValueError):
            first_change([[1]],[[1],[2]])

    def test_panels(self):
        rows = list(fresh())
        self.assertEqual(len({t[-1] for t in rows}),128)
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            self.assertEqual(a[-1].replace("Keep only","Discard").replace("Keep","Remove"),b[-1])

    def test_prior_gains_must_survive(self):
        parent = ["wrong"]*1184
        full = parent.copy()
        parent[5] = "pass"
        full[99] = "pass"
        guard = parent.copy()
        guard[1056:1058] = guard[1120:1122] = ["pass"]*2
        grades = dict(contrast=parent,full=full,guard=guard)
        self.assertFalse(evaluate(grades,[5])["passed"])
        guard[99] = "pass"
        self.assertTrue(evaluate(grades,[5])["passed"])
        guard[5] = "unsupported"
        self.assertFalse(evaluate(grades,[5])["passed"])
        with self.assertRaises(ValueError):
            evaluate(grades,[])


class ReuseReplay(TestCase):
    def test_work_includes_every_training_row(self):
        from slie_cpp.deployment import _shared_work
        data = bytearray(b"keep-fp32 2 1 2 3\nkeep-int4 3 1 2 3\nfit 4 1 2\n"
                         b"keep-int8 2 1 2 3\nfit 4 1 2\n")
        self.assertEqual(_shared_work(data,batch_suffixes=True),(1,9,1,5))
        self.assertEqual(_shared_work(data,reuse_replay=True),(1,7,2))
        self.assertEqual(_shared_work(data,batch_suffixes=True,reuse_replay=True),(1,7,2,1,4))

    def test_invalid_reuse(self):
        d = Deployment(TokenFixture(),"demo",mode="manual")
        for shared,formats,use in ((False,("int4",),True),(True,None,True),(True,("int4",),1)):
            with self.assertRaises(ValueError):
                d.fit_final_down("unused","unused","unused",[],replay_keys=(),share_prefix=shared,
                                  metal_replay=formats,reuse_replay=use)

    def test_worker_reuse(self):
        d = Deployment(TokenFixture(),"demo",mode="assisted")
        example = Repair("demo",1e10,2,(4,5,6),True,True,True,True)
        g = d.collect(replace(example,ids=(4,7,8),replay_only=True))
        worker = LearningWorker(d,"unused","unused",".",lambda _:None,replay_keys=(g,),
                                final_down_seed=42,metal_replay=(("int4","int8"),),
                                share_prefix=True,reuse_replay=True)
        with patch.object(d,"fit_final_down",side_effect=OSError("test")) as fit:
            with self.assertRaises(OSError):
                worker.on_verified(example)
            self.assertIs(fit.call_args.kwargs["reuse_replay"],True)
