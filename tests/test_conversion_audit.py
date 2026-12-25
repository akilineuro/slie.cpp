import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from slie_cpp.checkpoint_worker import CheckpointWorker
from slie_cpp.conversion_audit import breakdown, conversion_control, validate_evidence
from slie_cpp.deployment import EvidenceRejected
from slie_cpp.evaluation.engine import sha
from slie_cpp.guard_audit import compare


def records(winners, nll):
    return [[(1, x, nll)] for x in winners]


class Conversion(unittest.TestCase):
    def test_count_and_decompose(self):
        parent = records([1] * 5, 0.25)
        control = records([2, 2, 2, 1, 1], 0.125)
        final = records([1, 2, 3, 2, 1], 0.5)
        stats = breakdown(parent, control, final)
        self.assertEqual(
            stats,
            {
                "count": 5,
                "wrong_in_both": 2,
                "different_wrong_winners": 1,
                "wrong_only_after_edit": 1,
                "restored_after_edit": 1,
                "conversion_mean_nll_delta": -0.125,
                "edit_mean_nll_delta": 0.375,
            },
        )
        vote = {"confidence": compare(parent, final)}
        data = {
            "parent": "p",
            "candidate": "c",
            "control": "a" * 64,
            "groups": {"confidence": stats},
        }
        rows = [{"guard": "confidence"}] * 5
        validate_evidence(data, "p", "c", rows, vote)
        for k, v in (
            ("count", True),
            ("wrong_in_both", 1),
            ("different_wrong_winners", 3),
            ("conversion_mean_nll_delta", 0),
            ("edit_mean_nll_delta", float("nan")),
            ("prompt", "secret"),
        ):
            with self.assertRaises(ValueError):
                validate_evidence(
                    dict(data, groups={"confidence": dict(stats, **{k: v})}),
                    "p",
                    "c",
                    rows,
                    vote,
                )
        for key in ("parent", "candidate", "control"):
            with self.assertRaises(ValueError):
                validate_evidence(
                    dict(data, **{key: "unmatched"}), "p", "c", rows, vote
                )

    def test_alignment(self):
        base = records([1], 0)
        for row in (
            [],
            [[]],
            records([1, 1], 0),
            records([True], 1),
            records([1], float("inf")),
            [[(2, 1, 0)]],
        ):
            with self.assertRaises(ValueError):
                breakdown(base, row, base)
        with self.assertRaises(ValueError):
            breakdown(records([2], 0), base, base)

    def test_cleanup_and_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for invalid in (
                {},
                {"../x.weight": 4},
                {"blk.1.weight": -4},
                {"a.weight": 1},
            ):
                with (
                    self.assertRaises(ValueError),
                    conversion_control(root, invalid, root, root),
                ):
                    self.fail("invalid descriptor")

            def bridge(args, text):
                self.assertEqual(
                    (args[2] / "blk.7.ffn_up.weight.bin").read_bytes(), bytes(16)
                )
                args[3].write_bytes(b"control")
                return sha(args[3])

            with (
                patch(
                    "slie_cpp.conversion_audit.subprocess.check_output",
                    side_effect=bridge,
                ),
                self.assertRaises(RuntimeError),
                conversion_control(root, {"blk.7.ffn_up.weight": 16}, root, root),
            ):
                raise RuntimeError("injected")
            self.assertEqual(list(root.iterdir()), [])

    def test_worker_handoff(self):
        rows = [{"x": [1], "target": 1, "guard": "profile"}]
        class WorkerFixture(SimpleNamespace):
            _fit_input = CheckpointWorker._fit_input

        worker = WorkerFixture(
            parent="p",
            profile_hash="h",
            budget=1,
            build="build",
            model="model",
            python="python",
            profile="profile",
            _deployment=SimpleNamespace(_deadline=1),
        )
        for success in (True, False):
            worker._edit_radius = 2.0 if success else None
            worker._restore_confidence = False
            worker._align_native = False
            worker._cpu_fit = False
            worker._factor_bytes = 4096 if success else None

            def emit(args, success=success, **kw):
                self.assertIn("--audit-conversion", args)
                self.assertEqual("--edit-radius" in args, success)
                self.assertEqual("--factor-bytes" in args, success)
                if success:
                    self.assertEqual(args[args.index("--edit-radius")+1], "2.0")
                self.assertEqual(json.loads(Path(args[4]).read_text()), {"model": "p", "rows": rows})
                out = Path(args[5])
                out.mkdir()
                candidate = out / "candidate.gguf"
                candidate.write_bytes(b"fixture")
                (out / "candidate.sha256").write_text(sha(candidate))
                base = records([1], 0)
                final = records([1 if success else 2], 0)
                data = {
                    "parent": "p",
                    "candidate": sha(candidate),
                    "control": "b" * 64,
                    "groups": {"profile": breakdown(base, records([2], 0), final)},
                }
                (out / "training.json").write_text(
                    json.dumps(
                        {"model": "p", "profile_sha256": "h", "rows": rows, "budget": 1, "edit_radius": worker._edit_radius, "bounded_backtrack": success,
                         "factor_bytes": worker._factor_bytes}
                    )
                )
                (out / "guard_audit.json").write_text(
                    json.dumps({"profile": compare(base, final)})
                )
                (out / "conversion.json").write_text(json.dumps(data))
                if not success:
                    raise subprocess.CalledProcessError(1, args)

            with (
                tempfile.TemporaryDirectory() as tmp,
                patch("slie_cpp.checkpoint_worker.subprocess.run", side_effect=emit),
            ):
                if success:
                    self.assertTrue(
                        CheckpointWorker._train(worker, Path(tmp), rows).exists()
                    )
                else:
                    with self.assertRaises(EvidenceRejected):
                        CheckpointWorker._train(worker, Path(tmp), rows)
                self.assertEqual(
                    worker.last_conversion["groups"]["profile"]["restored_after_edit"],
                    int(success),
                )
