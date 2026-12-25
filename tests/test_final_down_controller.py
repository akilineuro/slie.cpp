from repair_fixture import TokenFixture
import sys
from pathlib import Path
import unittest
from dataclasses import replace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp.deployment import Deployment, LearningWorker, Repair, _down_payload, _check_down_fit


class FinalDownController(unittest.TestCase):
    def setUp(self):
        self.fit = Repair("test", 1e10, 2, (5, 6, 7, 8), True, True, True, True)
        self.keep = replace(self.fit, ids=(1,2,3,4), replay_only=True)
        self.d = Deployment(TokenFixture(), "test", mode="manual")

    def test_child_thread_budget(self):
        from unittest.mock import patch
        import os
        import tempfile
        a,b = self.d.collect(self.fit),self.d.collect(self.keep)
        for value in (0,129,False,2.5,"4"):
            with self.assertRaises(ValueError):
                self.d.fit_final_down("unused","unused","unused",[a],replay_keys=[b],
                                      requested=True,training_threads=value)
            with self.assertRaises(ValueError):
                LearningWorker(self.d,"unused","unused",".",lambda _:None,final_down_seed=1,
                               replay_keys=[b],training_threads=value)
        with self.assertRaises(ValueError):
            LearningWorker(self.d,"unused","unused",".",lambda _:None,training_threads=2)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,SLIE_THREADS="3"):
            for kw,expected in (({},"1"),({"training_threads":4},"4")):
                with patch("slie_cpp.deployment.subprocess.Popen",side_effect=OSError("fixture")) as spawn:
                    with self.assertRaisesRegex(OSError,"fixture"):
                        self.d.fit_final_down("unused","unused",Path(tmp)/"new",[a],replay_keys=[b],
                                              requested=True,**kw)
                    self.assertEqual(spawn.call_args.kwargs["env"]["SLIE_THREADS"],expected)
                    self.assertEqual(os.environ["SLIE_THREADS"],"3")

    def test_assisted_thread_override(self):
        from unittest.mock import patch
        d = Deployment(TokenFixture(),"test",mode="assisted")
        keep = d.collect(self.keep)
        worker = LearningWorker(d,"unused","unused",".",lambda _:None,
                                replay_keys=[keep],final_down_seed=17,training_threads=3)
        with patch.object(d,"fit_final_down",side_effect=OSError("fixture")) as fit:
            with self.assertRaisesRegex(OSError,"fixture"):
                worker.on_verified(self.fit)
            self.assertEqual(fit.call_args.kwargs["training_threads"],3)
            self.assertEqual(fit.call_args.kwargs["seed"],17)

    def test_teacher_forcing(self):
        self.assertEqual(_down_payload([self.fit], [self.keep]),
                         b"keep 2 1 2 3\nfit 7 5 6\nfit 8 5 6 7\n")

    def test_compact_rows(self):
        single = replace(self.fit,first=3)
        self.assertEqual(_down_payload([self.fit,single],[self.keep],compact=True),
                         b"keep 2 1 2 3\nspan 2 5 6 7 8\nfit 8 5 6 7\n")
        with self.assertRaises(ValueError):
            _down_payload([self.fit]*33,[self.keep],compact=True)
        with self.assertRaises(ValueError):
            self.d.fit_final_down("unused","unused","unused",[],replay_keys=[],compact=1)

    def test_replay_limit(self):
        self.assertEqual(_down_payload([self.fit]*32,[self.keep]*64).count(b"keep "),64)

    def test_bounds(self):
        for repairs, replay in (([],[self.keep]),([self.fit],[]),([self.fit]*33,[self.keep]),
                                 ([self.fit],[self.keep]*64+[replace(self.keep,first=3)]),
                                 ([replace(self.fit, first=19998, ids=(1,)*20000)], [self.keep])):
            with self.assertRaises(ValueError):
                _down_payload(repairs, replay)

    def test_report(self):
        report = dict(targets="2", protected_rows="2", steps="4", max_drift="1e-8",
                      training_nll="0.4", initial_nll="2", rank="4")
        _check_down_fit(report, 2, 2)
        for key, value in dict(targets="3", protected_rows="1", steps="25", max_drift="nan",
                               training_nll="2", initial_nll="inf", rank="33").items():
            with self.assertRaises(RuntimeError):
                _check_down_fit({**report,key:value}, 2, 2)

    def test_no_implicit_training(self):
        a, b = self.d.collect(self.fit), self.d.collect(self.keep)
        with self.assertRaises(PermissionError):
            self.d.fit_final_down("unused","unused","unused",[a],replay_keys=[b])
        for seed in (True, -1, 2**32, 1.2):
            with self.assertRaises(ValueError):
                self.d.fit_final_down("unused","unused","unused",[a],replay_keys=[b],seed=seed)
        with self.assertRaises(ValueError):
            LearningWorker(self.d, "unused", "unused", ".", lambda x:x, final_down_seed=42)
        self.d.configure("off")
        with self.assertRaises(PermissionError):
            self.d.fit_final_down("unused","unused","unused",[a],replay_keys=[b],requested=True)
