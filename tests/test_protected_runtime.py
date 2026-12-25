"""Model-derived protection policy tests, independent of the Qwen research checkpoint."""

from repair_fixture import TokenFixture
import sys
import time
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import _checkpoint_stamp
from slie_cpp.deployment import Deployment, LearningWorker, Repair, _check_sequence_fit
from slie_cpp.layout import ModelLayout, TensorLayout


class ProtectedRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelLayout(
            "fixture",
            "shared",
            256,
            512,
            2,
            12,
            8,
            16,
            2,
            1,
            32,
            True,
            0,
            True,
            True,
            {"shared": TensorLayout("F16", (8, 32), 0, 512)},
        )
        self.fix = Repair("local", time.time() + 300, 1, (1, 7), True, True, True, True)
        self.same = replace(self.fix, ids=(2, 7), replay_only=True)
        self.other = replace(self.same, ids=(3, 9))

    def test_plan_changes_with_shape_and_labels(self):
        plan = self.model.plan_protection
        self.assertEqual(plan([self.fix], [self.same, self.other]), (7, 1))
        self.assertIsNone(plan([self.fix], [self.other]))
        self.assertIsNone(
            plan([self.fix, replace(self.fix, ids=(8, 6))], [self.same, self.other])
        )
        self.assertIsNone(
            plan([replace(self.fix, ids=(1, 7, 7))], [self.same, self.other])
        )
        with self.assertRaises(ValueError):
            plan([replace(self.fix, ids=(1, 32))], [self.other])
        with self.assertRaises(ValueError):
            plan([replace(self.fix, ids=(1,) * 13)], [self.other])
        with self.assertRaises(ValueError):
            plan([replace(self.fix, ids=(1, k)) for k in range(9)], [self.other])

    def test_incompatible_layout(self):
        for attr in [
            {"hidden": 4},
            {"tensors": {}},
            {"cpu_fp32_kv": False},
            {"public_prefix_tokens": 1},
        ]:
            with self.assertRaises(ValueError):
                replace(self.model, **attr).validate_protection()

    def test_native_proof(self):
        result = {
            "margin_target": "7",
            "guarded_targets": "2",
            "protected_targets": "4",
            "max_protected_logit_drift": "0",
            "min_guard_margin": "1",
            "initial_nll": "3",
            "training_nll": "1",
            "dual_precision": "1",
            "positive_margin": "1",
            "targets": "2",
        }
        _check_sequence_fit(result, 1, 2, projection=(7, 1))
        for k, v in [
            ("guarded_targets", "4"),
            ("margin_target", "8"),
            ("protected_targets", "3"),
            ("max_protected_logit_drift", "0.01"),
            ("min_guard_margin", "nan"),
        ]:
            with self.assertRaises(RuntimeError):
                _check_sequence_fit({**result, k: v}, 1, 2, projection=(7, 1))

    def test_worker_binds_guards_and_checkpoint(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint"
            path.write_bytes(b"fixture")
            engine = Mock(_handle=1, _checkpoint_stamp=_checkpoint_stamp(path))
            engine.repair_bytes.return_value = b"fixture"
            engine.model_layout.return_value = self.model
            d = Deployment(engine, "local", mode="auto")
            anchor = d.collect(self.other)
            guard = d.collect(self.same)
            key = d.collect(self.fix)
            worker = LearningWorker(
                d, "fit", path, folder, Mock(), protect=True, replay_keys=[anchor]
            )
            with patch.object(
                d, "fit_sequence", side_effect=RuntimeError("stop after planning")
            ) as fit:
                with self.assertRaisesRegex(RuntimeError, "stop after planning"):
                    worker.poll()
                self.assertEqual(fit.call_args.args[-1], (key,))
                self.assertEqual(fit.call_args.kwargs["replay_keys"], (anchor, guard))
                self.assertEqual(fit.call_args.kwargs["_projection"], (7, 1))
                path.write_bytes(b"new checkpoint")
                with self.assertRaises(PermissionError):
                    worker.poll()
                fit.assert_called_once()

    def test_no_silent_unprotected_fallback(self):
        d = Deployment(TokenFixture(), "local", mode="auto")
        with self.assertRaises(ValueError):
            LearningWorker(d, "fit", "file", ".", Mock(), protect=True)
        with self.assertRaises(ValueError):
            LearningWorker(
                d,
                "fit",
                "file",
                ".",
                Mock(),
                protect=True,
                replay_keys=["a"],
                epochs=21,
            )


if __name__ == "__main__":
    unittest.main()
