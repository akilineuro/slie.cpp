from repair_fixture import TokenFixture
from dataclasses import replace
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments"),str(ROOT/"python")]
try:
    from slie_cpp.deployment import Deployment,LearningWorker,Repair,_down_payload,_shared_work
    from zero_fit import fresh,opposite,train_row
    from audit_zero import evaluate,TOTAL,OLD
finally:
    del sys.path[:3]


class MetalTargets(TestCase):
    def setUp(self):
        self.fit = Repair("demo",1e10,2,(4,5,6,7,8,9),True,True,True,True)
        self.keep = replace(self.fit,first=3,ids=(4,5,3,2,1),replay_only=True)

    def test_prompt_boundary(self):
        payload = _down_payload([self.fit],[self.keep],share_prefix=True,
                                metal_targets="int4",target_windows=((2,3),),
                                metal_replay=(("fp32","int8"),))
        self.assertEqual(payload,b"keep-fp32 3 4 5 3 2\nkeep-int8 3 4 5 3 2\nspan-at 2 3 4 5 6 7 8\n")
        self.assertEqual(_shared_work(payload,batch_suffixes=True,reuse_replay=True),(1,4,2,1,1))
        self.assertEqual(_shared_work(payload,batch_suffixes=True),(1,7,1,2))
        self.assertEqual(self.fit.first,2)
        self.assertEqual(self.fit.ids[-1],9)

    def test_split_guard_history(self):
        other = replace(self.keep,first=2)
        payload = _down_payload([self.fit],[self.keep,other],metal_targets="int4",
                                metal_replay=("int4","int8"),replay_windows=((1,1),(2,2)))
        self.assertEqual(payload,b"keep-int4 3 4 5 3\nkeep-at-int8 2 3 4 5 3\nspan-at 2 2 4 5 6 7 8 9\n")
        self.assertEqual(_shared_work(payload,reuse_replay=True),(1,3,1))

    def test_reject_windows(self):
        for fmt,windows in ((None,((1,1),)),("bad",None),(False,None),(("fp32",),None),
                            ("int4",()),("int4",((0,1),)),("int4",((1,5),)),
                            ("fp32",((1,True),)),("int8",((2,1),))):
            with self.assertRaises(ValueError):
                _down_payload([self.fit],[self.keep],metal_targets=fmt,target_windows=windows)

    def test_target_limit(self):
        fit = replace(self.fit,ids=(4,5)+(7,)*65)
        with self.assertRaises(ValueError):
            _down_payload([fit],[self.keep],metal_targets="fp32")
        self.assertTrue(_down_payload([fit],[self.keep],metal_targets="fp32",
                                      target_windows=((2,65),)).endswith(b" 7\n"))

    def test_worker(self):
        d = Deployment(TokenFixture(),"demo",mode="assisted")
        guard = d.collect(self.keep)
        with self.assertRaises(ValueError):
            LearningWorker(d,"unused","unused",".",lambda _:None,metal_targets="fp32")
        worker = LearningWorker(d,"unused","unused",".",lambda _:None,final_down_seed=9,
                                replay_keys=(guard,),metal_targets="bf16",pace_metal=True)
        with patch.object(d,"fit_final_down",side_effect=OSError("test")) as mocked:
            with self.assertRaises(OSError):
                worker.on_verified(self.fit)
            self.assertEqual(mocked.call_args.kwargs["metal_targets"],"bf16")
            self.assertIs(mocked.call_args.kwargs["pace_metal"],True)

    def test_pacing_requires_opt_in(self):
        for paced, options in ((False,dict(metal_targets="int4")),
                               (True,dict(metal_targets="int4")),
                               (True,dict(metal_replay=("int8",)))):
            d = Deployment(TokenFixture(),"demo",mode="manual")
            k,g = d.collect(self.fit),d.collect(self.keep)
            if paced:
                options["pace_metal"] = True
            with patch("slie_cpp.deployment.subprocess.Popen",side_effect=OSError("test")) as start:
                with self.assertRaises(OSError):
                    d.fit_final_down("unused","unused","unused",[k],requested=True,replay_keys=(g,),**options)
                self.assertEqual(start.call_args.args[0].count("--pace-metal"),int(paced))

    def test_incompatible_flags(self):
        d = Deployment(TokenFixture(),"demo",mode="manual")
        k,g = d.collect(self.fit),d.collect(self.keep)
        with patch("slie_cpp.deployment.subprocess.Popen") as start:
            for args in (dict(pace_metal=True),dict(pace_metal=1,metal_targets="fp32"),
                         dict(metal_targets="int4",center_triples=True),
                         dict(metal_targets="int8",match_triples="margin"),
                         dict(metal_targets="int4",target_windows=((1,9),))):
                with self.assertRaises(ValueError):
                    d.fit_final_down("unused","unused","unused",[k],requested=True,replay_keys=(g,),**args)
            start.assert_not_called()


class ZeroTrial(TestCase):
    def test_span(self):
        prompt = [12,14]
        good,bad = [3,58,15,25,9],[3,58,17]
        self.assertEqual(train_row("first",prompt,good,bad,True),["span-at",2,4,12,14,3,58,15])
        self.assertEqual(train_row("span",prompt,good,bad,True),["span-at",2,4,12,14,*good])
        with self.assertRaises(ValueError):
            train_row("first",prompt,good,[3,59,17],True)

    def test_pair_binding(self):
        rows = list(fresh())
        self.assertEqual(len({t[-1] for t in rows}),128)
        for i in range(0,64,2):
            self.assertEqual(opposite(rows,i),i+1)
        with self.assertRaises(ValueError):
            opposite(rows+[rows[1]],0)

    def test_gate(self):
        pairs = [[i,i+1] for i in range(0,16,2)]
        a = ["wrong"]*TOTAL
        a[19] = "unsupported"
        b = a.copy()
        b[:16] = ["pass"]*16
        b[OLD:OLD+2] = b[-2:] = ["pass"]*2
        def passes():
            return evaluate("int4",a,b,[19],[19],pairs)["passed"]
        self.assertTrue(passes())
        self.assertFalse(evaluate("int4",a,b,[19],[],pairs)["passed"])
        for i in (0,1,OLD,TOTAL-1):
            b[i] = "wrong"
            self.assertFalse(passes())
            b[i] = "pass"
        a[100] = "pass"
        self.assertFalse(passes())
