"""Public fixture only. Exercise the shared worker through the normal journal."""

import struct
import unittest
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_checkpoint_worker as fixtures
from slie_cpp.checkpoint_worker import PlanningRejected
from slie_cpp.evaluation.completion import Completion
from slie_cpp.shared_checks import (
    capacity,
    opening_vote,
    paired_gain,
    preview,
    qualified,
    repair_openings,
)
from slie_cpp.shared_worker import SharedProjectionWorker
from test_releases import digest


def comparison(assessment, parent, candidate, *, success=False):
    group = {
        "repair": [[False, success]],
        "retention": [[True, True]],
        "held_out": [[False, success]],
    }
    levels = {
        name: {"plain": group, "catalog": group} for name in ("parent", "original")
    }
    return {
        "inputs": digest(assessment.manifest),
        "models": {
            "original": assessment.original,
            "parent": parent,
            "candidate": candidate,
        },
        "first_token": levels,
        "comparisons": levels,
    }


class Checks(unittest.TestCase):
    def test_group_and_retention_gates(self):
        a = SimpleNamespace(
            manifest=b"trial",
            original="o",
            targets=[
                (name, 1, b"x")
                for name in ("repair", "retention", "held_out", "held_out")
            ],
        )
        zero = comparison(a, "p", "c")
        new = comparison(a, "p", "e", success=True)
        zero["first_token"]["parent"]["plain"]["held_out"].append([False, False])
        new["first_token"]["parent"]["plain"]["held_out"].append([False, False])
        self.assertTrue(capacity(a, zero, "p", "c", (1, 1))["passed"])
        self.assertTrue(qualified(a, zero, new, (2,)))
        self.assertFalse(qualified(a, zero, new, (1, 1)))
        zero["first_token"]["parent"]["plain"]["held_out"][1][1] = True
        self.assertFalse(capacity(a, zero, "p", "c", (1, 1))["passed"])
        self.assertFalse(qualified(a, zero, new, (2,)))
        with self.assertRaises(ValueError):
            capacity(a, zero, "p", "c", (1,))
        with self.assertRaises(PermissionError):
            capacity(a, zero, "p", "wrong", (2,))

    def test_distinct_wins_cannot_establish_a_shared_gain(self):
        from copy import deepcopy

        a = SimpleNamespace(
            manifest=b"trial",
            original="o",
            targets=[
                (g, 1, b"x") for g in ("repair", "retention", "held_out", "held_out")
            ],
        )
        zero = comparison(a, "p", "c")
        new = comparison(a, "p", "e", success=True)
        zero["first_token"]["parent"]["plain"]["held_out"].append([False, False])
        new["first_token"]["parent"]["plain"]["held_out"].append([False, False])
        for role in ("original", "parent"):
            for mode in ("plain", "catalog"):
                for report in (zero, new):
                    report["first_token"][role][mode] = deepcopy(
                        report["first_token"][role][mode]
                    )
            new["first_token"][role]["catalog"]["held_out"].reverse()
        self.assertFalse(qualified(a, zero, new, (2,)))
        for role in ("original", "parent"):
            new["first_token"][role]["catalog"]["held_out"][0][1] = True
        self.assertTrue(qualified(a, zero, new, (2,)))
        self.assertEqual(paired_gain([True], [False], [True], [True]), 1)
        self.assertEqual(paired_gain([True], [True], [True], [True]), 0)
        with self.assertRaises(ValueError):
            paired_gain([False], [False], [True], [])

    def test_openings_bind_reordered_prompts_and_exclude_unrelated_replay(self):
        a = SimpleNamespace(
            targets=(("repair", 2, b"a"), ("repair", 5, b"b")),
            encoded=((9,), (1,), (4,), (9, 1), (9, 4)),
        )
        seq = [
            ([4], [5]),
            ([7], [8]),
            ([1], [2]),
            ([9, 4], [5]),
            ([9, 7], [8]),
            ([9, 1], [2]),
        ]
        scores = {
            m: {"repair": [[False, False], [False, True]]} for m in ("plain", "catalog")
        }
        converted = {"first_token": {"original": scores, "parent": scores}}
        known = repair_openings(a, converted, seq)
        self.assertEqual(known, {0: True, 2: False, 3: True, 5: False})
        self.assertTrue(opening_vote(known, [True] * 6)["passed"])
        self.assertFalse(
            opening_vote(known, [True, True, False, True, True, True])["passed"]
        )
        self.assertFalse(
            opening_vote(known, [True, True, True, False, True, True])["passed"]
        )
        seq[-1] = ([9, 4], [2])
        with self.assertRaises(PermissionError):
            repair_openings(a, converted, seq)

    def test_preview_checks_both_schedules_and_conversion(self):
        seq = [([1], [2, 3]), ([4], [2, 3])]

        def lines(winners):
            return [{"ids": (i, 3), "stopped": True} for i in winners]

        def traces(winners):
            return [[(2, i, 0.0), (3, 3, 0.0)] for i in winners]

        states = [(7, 7), (2, 7), (7, 2)]
        with (
            patch(
                "slie_cpp.shared_checks.greedy_lines",
                side_effect=list(map(lines, states)),
            ),
            patch(
                "slie_cpp.shared_checks.scores",
                side_effect=[traces(w) for w in states for _ in range(2)],
            ),
        ):
            result = preview(
                None,
                None,
                "blk.3.attn_v.weight",
                (1.0,),
                seq,
                3,
                lambda: None,
                openings={0: True, 1: False},
            )
        self.assertEqual(result["openings"]["groups"]["plain"]["losses"], 1)
        self.assertEqual(result["openings"]["groups"]["prefixed"]["gains"], 1)
        self.assertEqual(result["lost"], {"parent": 0, "control": 1})
        self.assertFalse(result["passed"])
        with (
            patch("slie_cpp.shared_checks.greedy_lines", return_value=lines((2, 2))),
            patch(
                "slie_cpp.shared_checks.scores",
                side_effect=[traces((2, 2)), traces((7, 2))],
            ),
            self.assertRaisesRegex(ValueError, "schedule"),
        ):
            preview(None, None, "blk.3.attn_v.weight", (1.0,), seq, 3, lambda: None)


class LifecycleBase(unittest.TestCase):
    automatic = False

    def setUp(self):
        f = self.f = fixtures.Worker()
        self.addCleanup(f.doCleanups)
        f.setUp()
        f.sequence_batch()
        f.assessment = replace(
            f.assessment, completion=Completion((b"xx", b"yy", b"zz"), 3, "line")
        )
        planning = f.bank()
        projection = "blk.1.attn_v.weight"
        layout = SimpleNamespace(
            architecture="qwen2",
            tensors={projection: SimpleNamespace(shape=(2, 1))},
            computation_graph=lambda: SimpleNamespace(candidates={projection: "attn"}),
        )
        engine = f.patch("slie_cpp.shared_worker.Engine")
        engine.return_value.__enter__.return_value.model_layout.return_value = layout
        source = {"projection": projection}
        if self.automatic:
            from slie_cpp.acquisition_bank import AcquisitionBank

            panels = [
                {"prompts": tuple((i,) for i in range(j, j + 8)), "answers": (7, 8)}
                for j in (100, 108)
            ]
            f.patch(
                "slie_cpp.acquisition_bank.AcquisitionBank.encode", return_value=panels
            )
            source = {
                "acquisition": AcquisitionBank(
                    "local", f.a, f.p.release_generation, (), f.r.expires, True
                )
            }
        self.w = SharedProjectionWorker(
            f.d,
            f.base,
            f.root,
            python="unused",
            build=".",
            profile=f.profile,
            budget=2,
            batch_size=1,
            evaluate=f.evaluate,
            assessment=f.assessment,
            calibration=f.w.calibration,
            planning=planning,
            **source,
        )
        f.patch(
            "slie_cpp.planning_guards.scores",
            side_effect=[
                [[(0, i, 1.0)] for i in range(4, 8)],
                [[(i, i, 1.0)] for i in range(4, 8)],
            ],
        )
        f.p._live.engine.repair_bytes = lambda ids: b"public"
        x = ((1,), (3,))
        head = f.assessment.encoded[0]
        ctx = SimpleNamespace(
            targets=((2, 7, 8), (4, 9, 8)),
            encoded=(head, *x, *(head + i for i in x)),
            rows=list,
            plain_lengths=(1, 3),
            protected=(3, 3),
        )
        self.context = ctx
        f.patch("slie_cpp.checkpoint_worker.ReplayContext.prepare", return_value=ctx)
        self.zero = comparison(f.assessment, f.a, "c")
        f.measure.side_effect = lambda *a, **kw: self.zero
        f.patch(
            "slie_cpp.shared_worker.conversion_control",
            return_value=nullcontext((None, "c")),
        )
        self.w._propose = Mock(return_value=struct.pack("<ff", 1, 0))
        self.preview = f.patch(
            "slie_cpp.shared_worker.preview",
            return_value={"passed": False, "lost": {"parent": 1}},
        )
        self.native = f.patch("slie_cpp.shared_worker.evaluate")
        self.export = f.patch("slie_cpp.shared_worker.subprocess.check_output")


class AutomaticLifecycle(LifecycleBase):
    automatic = True

    def reply(self, key, reason, *, stale=False):
        import hashlib
        import json

        def simulate(argv, **kw):
            self.assertEqual(argv[2], "slie_cpp.acquisition_child")
            payload = kw["input"]
            self.assertNotIn("rows", json.loads(payload))
            return json.dumps(
                {
                    "request": "wrong"
                    if stale
                    else hashlib.sha256(payload).hexdigest(),
                    "projection": key,
                    "reason": reason,
                }
            ).encode()

        self.export.side_effect = simulate

    def test_unsupported_plan_blocks_training(self):
        self.reply(None, "dense_confirmation_failed")
        with self.assertRaisesRegex(PlanningRejected, "dense_confirmation_failed"):
            self.w.poll()
        self.w._propose.assert_not_called()
        self.assertIsNone(self.w.last_capacity)
        self.assertIsNone(self.w._projection)

    def test_supported_plan_still_obeys_veto(self):
        projection = "blk.1.attn_v.weight"
        self.reply(projection, "supported")
        with self.assertRaisesRegex(PlanningRejected, "prior response"):
            self.w.poll()
        self.assertEqual(self.w._projection, projection)
        self.assertEqual(self.w._elements, 2)
        self.w._propose.assert_called_once()
        self.f.evaluate.assert_not_called()

    def test_mismatched_result(self):
        from slie_cpp.deployment import EvidenceRejected

        self.reply("blk.1.attn_v.weight", "supported", stale=True)
        with self.assertRaisesRegex(EvidenceRejected, "unbound acquisition"):
            self.w.poll()
        self.w._propose.assert_not_called()


class SharedLifecycle(LifecycleBase):
    def test_prefixed_repair_reaches_child_and_both_preview_checks(self):
        self.context.protected = (1, 3)
        self.preview.return_value = {
            "lost": {"parent": 0, "control": 0},
            "passed": True,
            "openings": {"passed": True},
        }
        self.native.side_effect = [{"feasible": True}, {"feasible": False}]
        with (
            patch("slie_cpp.prefixed_repairs.scores", return_value=[self.f.traces[0]]),
            self.assertRaisesRegex(PlanningRejected, "prefixed"),
        ):
            self.w.poll()
        root = list(self.context.encoded[3])
        row = {"x": root + [2], "target": 7, "repair": True}
        self.assertEqual(self.w.last_prefixed_repairs, 1)
        self.assertIn(row, self.w._propose.call_args.args[1])
        self.assertIn((tuple(row["x"]), 7), self.preview.call_args.kwargs["repairs"])
        self.assertIn(row, self.native.call_args.args[1])
        self.export.assert_not_called()

    def test_infeasible_before_training(self):
        self.zero["first_token"]["parent"]["plain"]["held_out"][0][1] = True
        with self.assertRaisesRegex(PlanningRejected, "headroom"):
            self.w.poll()
        self.w._propose.assert_not_called()
        self.preview.assert_not_called()
        self.export.assert_not_called()
        self.assertEqual(self.f.p.active_digest, self.f.a)

    def test_preview_veto_is_journaled(self):
        self.preview.return_value["margins"] = {"requested_lead": 2.0}
        with self.assertRaisesRegex(PlanningRejected, "prior response"):
            self.w.poll()
        self.w._propose.assert_called_once()
        self.assertTrue(self.preview.call_args.kwargs["repairs"])
        self.assertEqual(self.w.last_step_rejection["margins"], {"requested_lead": 2.0})
        self.native.assert_not_called()
        self.export.assert_not_called()
        self.assertEqual(
            self.f.p._journal.db.execute(
                "SELECT action FROM history ORDER BY id DESC LIMIT 1"
            ).fetchone(),
            ("reject_step",),
        )
        self.f.evaluate.assert_not_called()

    def test_native_guard_veto_and_successful_export_boundary(self):
        self.preview.return_value = {
            "lost": {"parent": 0, "control": 0},
            "passed": True,
            "openings": {"passed": True},
        }
        self.native.return_value = {"feasible": False}
        with self.assertRaisesRegex(PlanningRejected, "native preview"):
            self.w.poll()
        self.export.assert_not_called()

    def test_suffix_only_update_skips_remaining_preview_and_export(self):
        self.preview.return_value = {
            "lost": {"parent": 0, "control": 0},
            "passed": True,
            "openings": {"passed": False, "groups": {}},
        }
        with self.assertRaisesRegex(PlanningRejected, "first-token"):
            self.w.poll()
        self.native.assert_not_called()
        self.export.assert_not_called()

    def test_reaches_export_only_after_checks(self):
        self.preview.return_value = {
            "lost": {"parent": 0, "control": 0},
            "passed": True,
            "openings": {"passed": True},
        }
        self.native.return_value = {"feasible": True}
        self.export.side_effect = RuntimeError("export boundary")
        with self.assertRaisesRegex(RuntimeError, "export boundary"):
            self.w.poll()
        self.native.assert_called_once()
        self.export.assert_called_once()

    def test_solver_reasons_are_limited_and_do_not_export(self):
        from slie_cpp.projection_status import REASONS, rejection_code
        from slie_cpp.training_scratch import NO_IMPROVEMENT

        self.assertEqual(
            rejection_code(ArithmeticError("untrusted message")), NO_IMPROVEMENT
        )
        for code, reason in REASONS.items():
            self.assertEqual(rejection_code(ArithmeticError(reason)), code)
        del self.w._propose
        code = rejection_code(ArithmeticError("incompatible active inequalities"))
        with (
            patch(
                "slie_cpp.shared_worker.subprocess.run",
                return_value=SimpleNamespace(returncode=code),
            ),
            self.assertRaisesRegex(PlanningRejected, "incompatible active"),
        ):
            self.w.poll()
        self.assertEqual(
            self.w.last_step_rejection, {"solver": REASONS[code], "prefixed_repairs": 0}
        )
        self.export.assert_not_called()
        self.preview.assert_not_called()

    def test_training_receipt_and_input_separation(self):
        import json
        from pathlib import Path

        from slie_cpp.deployment import EvidenceRejected

        request = [{"x": [1], "target": 2, "repair": True}]

        def simulate(argv, **kwargs):
            source = Path(argv[-2])
            self.assertEqual(
                set(json.loads(source.read_bytes())),
                {"rows", "parent", "projection", "budget", "generation", "profile"},
            )
            self.assertEqual(json.loads(source.read_bytes())["rows"], request)
            raw = struct.pack("<ff", 0.0, 1.0)
            (source.parent / "proposal.bin").write_bytes(raw)
            (source.parent / "receipt.json").write_text(
                json.dumps(
                    {
                        "request": argv[-1],
                        "delta": digest(raw) if valid else digest(b"other"),
                    }
                )
            )
            return SimpleNamespace(returncode=0, check_returncode=lambda: None)

        self.w._trainer_fds = ()
        del self.w._propose
        with patch("slie_cpp.shared_worker.subprocess.run", side_effect=simulate):
            for valid in (True, False):
                dest = self.f.root / str(valid)
                dest.mkdir()
                if valid:
                    self.assertEqual(
                        self.w._propose(dest, request), struct.pack("<ff", 0.0, 1.0)
                    )
                else:
                    with self.assertRaises(EvidenceRejected):
                        self.w._propose(dest, request)

    def test_revoked_during_training_never_previews(self):
        def revoke(*args):
            self.f.d.forget(self.f.key)
            return struct.pack("<ff", 1, 0)

        self.w._propose.side_effect = revoke
        with self.assertRaises(PermissionError):
            self.w.poll()
        self.preview.assert_not_called()
        self.export.assert_not_called()
