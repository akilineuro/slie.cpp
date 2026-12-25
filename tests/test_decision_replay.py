from repair_fixture import TokenFixture
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from dataclasses import replace
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments"),str(ROOT/"python")]
try:
    from slie_cpp.deployment import Repair,Deployment,_replay_windows,_down_payload
    from decision_transfer import fit, evaluate
finally:
    del sys.path[:3]


class DecisionReplay(TestCase):
    train = Repair("test",1e10,2,(1,2,17),True,True,True,True)
    guard = replace(train,ids=(1,3,5,7,9,11,13,15,17,19),replay_only=True)

    def test_native_indices(self):
        record = self.guard
        full = b"keep-fp32 2 1 3 5 7 9 11 13 15 17\n"
        for first in range(1,9):
            for last in range(first,9):
                selected, = _replay_windows([record],((first,last),))
                self.assertEqual(selected.first,1+first)
                self.assertEqual(selected.ids,record.ids[:2+last])
                payload = _down_payload([self.train],[selected],metal_replay=("fp32",))
                self.assertEqual(payload,fit.window(full,first,last)+b"fit 17 1 2\n")
        self.assertEqual(record.first,2)
        self.assertEqual(_down_payload([self.train],_replay_windows([record],((2,3),))),
                         b"keep 3 1 3 5 7\nfit 17 1 2\n")

    def test_windows_fail_before_start(self):
        d = Deployment(TokenFixture(),"test",mode="manual")
        key,guard = d.collect(self.train),d.collect(self.guard)
        def run(windows,requested=True):
            return d.fit_final_down("unused","unused","unused",[key],replay_keys=[guard],
                                    replay_windows=windows,requested=requested)
        with patch("slie_cpp.deployment.subprocess.Popen") as start:
            for bad in ((),((1,2),(1,2)),((True,2),),((1,9),),((1,),),((0,1),),
                        ((3,2),),([1,2],),[(1,2)],((1,2.0),)):
                with self.assertRaises(ValueError):
                    run(bad)
            with self.assertRaises(PermissionError):
                run(((1,2),),False)
            d.forget(guard)
            with self.assertRaises(PermissionError):
                run(((1,2),))
            start.assert_not_called()

    def test_coverage_and_veto(self):
        tasks = [None]*368+list(fit.reserved())
        self.assertEqual(len({t[-1] for t in fit.reserved()}),32)
        parent = ["wrong"]*400
        parent[0] = parent[376] = parent[392] = "pass"
        child = parent.copy()
        child[368] = child[384] = "pass"
        def passed():
            return evaluate(tasks,list(range(14)),dict(parent=parent,compact=child))["compact"]["passed"]
        self.assertTrue(passed())
        parent[376] = "wrong"
        self.assertFalse(passed())
        parent[376] = "pass"
        child[0] = "unsupported"
        self.assertFalse(passed())

    def test_assisted_configuration(self):
        from slie_cpp.deployment import LearningWorker
        d = Deployment(TokenFixture(),"test",mode="assisted")
        guard = d.collect(self.guard)
        def worker(**options):
            return LearningWorker(d,"unused","unused",".",lambda _:None,
                                  replay_keys=[guard],**options)
        for kw in (dict(metal_replay=("int8",)),dict(replay_windows=((2,5),)),
                   dict(final_down_seed=1,replay_windows=((0,4),)),
                   dict(final_down_seed=1,metal_replay=("int5",))):
            with self.assertRaises(ValueError):
                worker(**kw)
        w = worker(final_down_seed=1,replay_windows=((2,5),),metal_replay=("int8",))
        with patch.object(d,"fit_final_down",side_effect=OSError("fixture")) as fit_job:
            with self.assertRaisesRegex(OSError,"fixture"):
                w.on_verified(self.train)
            self.assertEqual(fit_job.call_args.kwargs["replay_windows"],((2,5),))
            self.assertEqual(fit_job.call_args.kwargs["metal_replay"],("int8",))
            self.assertEqual(fit_job.call_args.kwargs["replay_keys"],(guard,))
