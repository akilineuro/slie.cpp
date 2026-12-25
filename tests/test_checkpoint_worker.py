"""Isolated release approvals with fake engine and artifact, never for live use."""

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from slie_cpp.calibration import Calibration, Continuation, ReferenceCache, _Response
from slie_cpp.checkpoint_worker import (
    AssessmentInfeasible,
    AssessmentRejected,
    CalibrationRejected,
    CheckpointWorker,
    PlanningRejected,
    PreviouslyRejected,
    ReferenceConflict,
    ShadowRejected,
    check_manifest,
    prefix_id,
)
from slie_cpp.deployment import Deployment, EvidenceRejected, Repair
from slie_cpp.evaluation.checkpoint import Assessment, Completion
from slie_cpp.evaluation.verified_changes import LineEvidence
from slie_cpp.verified_planning import VerifiedPlanning
from slie_cpp.learning_runtime import LearningRuntime, PublicTask
from slie_cpp.planning_guards import PlanningBank
from slie_cpp.profile_inputs import advance, binding, initial
from slie_cpp.releases import ReleaseEvidence, open_release
from slie_cpp.review import IndependentReview, ReviewDecision
from slie_cpp.shadow import ShadowPanel
from test_checkpoint_pair import Fake
from test_releases import digest, evidence


_MEASURE = Assessment.measure
_READINESS = Assessment.readiness


class ProcessRecovery(unittest.TestCase):
    def test_surviving_trainer_keeps_lease_until_exit(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            unrelated = root / (".slie-fit-" + "a" * 32)
            unrelated.mkdir(mode=0o700)
            sentinel = unrelated / "decisions.json"
            sentinel.write_text("unrelated")
            program = """
import os, subprocess, sys, time
from pathlib import Path
from test_checkpoint_worker import Worker
case = Worker()
root = Path(sys.argv[1])
case.start_worker(root)
del case.w._train
def run(args, **kwargs):
    source = Path(args[4])
    (source.parent / 'link').symlink_to(root / 'base')
    child = subprocess.Popen([sys.executable, '-c', sys.argv[2], str(source)],
                             pass_fds=kwargs['pass_fds'], stdout=kwargs['stdout'],
                             stderr=kwargs['stderr'])
    for _ in range(500):
        if (root / 'ready').exists():
            os._exit(75)
        if child.poll() is not None:
            raise RuntimeError('trainer exited early')
        time.sleep(.01)
    raise TimeoutError
subprocess.run = run
case.w.poll()
"""
            trainer = """
from pathlib import Path
import sys, time
source = Path(sys.argv[1])
root = source.parent.parent
assert source.read_bytes()
(root / 'ready').touch()
for _ in range(1000):
    if (root / 'finish').exists():
        assert source.read_bytes()
        (root / 'done').touch()
        break
    time.sleep(.01)
"""
            child = subprocess.run(
                [sys.executable, "-c", program, str(root), trainer],
                cwd=Path(__file__).resolve().parent.parent,
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join(
                        ("tests", "python", "experiments", ".")
                    ),
                },
                timeout=20,
            )
            self.assertEqual(child.returncode, 75)
            case = Worker()
            self.addCleanup(case.doCleanups)
            try:
                case.start_worker(root, recover=True)
                db = case.p._journal.db
                ((name,),) = db.execute("SELECT path FROM training_scratch").fetchall()
                owned = Path(name)
                self.assertTrue((owned / "decisions.json").is_file())
                self.assertEqual(case.p.active_digest, case.a)
            finally:
                (root / "finish").touch()
            for _ in range(500):
                if not owned.exists():
                    break
                time.sleep(0.01)
            self.assertTrue((root / "done").exists())
            self.assertFalse(owned.exists())
            self.assertEqual(sentinel.read_text(), "unrelated")
            self.assertEqual(case.base.read_bytes(), b"base")
            case.p.close()
            reopened = case.open()
            self.assertEqual(
                reopened._journal.db.execute(
                    "SELECT * FROM training_scratch"
                ).fetchall(),
                [],
            )
            reopened.close()

    def test_process_exit_after_link_before_stage(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        program = """
import os, sys
from pathlib import Path
from test_checkpoint_worker import Worker
case = Worker()
case.start_worker(Path(sys.argv[1]))
fit = case.w._train
def training(path, rows):
    (path / "decisions.json").write_text("synthetic")
    return fit(path, rows)
case.w._train = training
case.p.stage = lambda *args, **kwargs: os._exit(74)
case.w.poll()
"""
        child = subprocess.run(
            [sys.executable, "-c", program, str(root)],
            cwd=Path(__file__).resolve().parent.parent,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(("tests", "python", "experiments", ".")),
            },
            timeout=30,
        )
        self.assertEqual(child.returncode, 74)
        (decision,) = root.rglob("decisions.json")
        self.assertEqual(decision.read_text(), "synthetic")
        case = Worker()
        self.addCleanup(case.doCleanups)
        case.start_worker(root, recover=True)
        self.assertFalse(decision.parent.exists())
        self.assertEqual(case.p.active_digest, case.a)
        self.assertEqual(case.p.release_generation, 1)
        self.assertEqual(case.artifacts[case.b].read_bytes(), b"next")
        self.assertEqual(case.w.poll(), case.b)
        case.evaluate.assert_called_once()
        case.p.close()
        recovered = case.open()
        self.assertEqual(recovered.active_digest, case.b)
        recovered.rollback(candidate=case.b)
        recovered.close()
        self.assertEqual(case.open().active_digest, case.a)
        self.assertEqual(case.base.read_bytes(), b"base")


class Worker(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.start_worker(Path(scratch.name))

    def start_worker(self, root, *, recover=False):
        self.worker_patches = []
        self.root = root
        self.a, self.b = digest(b"base"), digest(b"next")
        self.base = self.root / "base"
        if not recover:
            self.base.write_bytes(b"base")
        self.profile = self.root / "profile"
        if not recover:
            self.profile.write_bytes(b"profile")
        self.artifacts = {self.a: self.base, self.b: self.root / (self.b + ".gguf")}
        self.patch("slie_cpp.checkpoints.Engine", Fake)
        self.audit = self.patch(
            "slie_cpp.checkpoint_worker.audit",
            return_value={"confidence": {"passed": True}},
        )
        self.p = self.open() if recover else self.open(initial=self.a)
        self.d = Deployment(self.p, "local", mode="auto")
        self.r = Repair("local", time.time() + 200, 1, (1, 2), True, True, True, True)
        self.key = self.d.collect(self.r)
        self.guard = self.d.collect(replace(self.r, ids=(3, 4), replay_only=True))
        ev = evidence(self.a, self.b)
        header = (7,) * 64
        self.assessment = Assessment(
            Calibration(self.base, ("one", "two", "three"), "public"),
            (("repair", 2, b"x"), ("retention", 4, b"y"), ("held_out", 6, b"z")),
            (header, (1,), (20,), (21,), header + (1,), header + (20,), header + (21,)),
            self.a,
        )
        raw = self.assessment.manifest
        report = json.loads(ev.report)
        report["inputs"] = digest(raw)
        body = json.dumps(report).encode()
        self.ev = ReleaseEvidence(body, digest(body), raw)
        self.readiness = self.patch(
            "slie_cpp.evaluation.checkpoint.Assessment.readiness",
            autospec=True,
            side_effect=lambda panel, *args, **kwargs: {
                "passed": True,
                "inputs": digest(panel.manifest),
            },
        )
        self.measure = self.patch(
            "slie_cpp.evaluation.checkpoint.Assessment.measure",
            return_value={
                "comparisons": {
                    "parent": report["results"],
                    "original": report["results"],
                },
                "inputs": digest(raw),
                "passed": True,
            },
        )
        self.evaluate = Mock(return_value=self.ev)
        self.encoding = ((7,) * 64, (5,), (7,) * 64 + (5,))
        self.encode = self.patch(
            "slie_cpp.calibration.Calibration.encode",
            autospec=True,
            side_effect=lambda bank, *_: (
                self.assessment.encoded
                if bank is self.assessment.bank
                else self.encoding
            ),
        )
        self.baseline = {k: [(8, b"word")] for k in ("plain", "header", "cached")}
        self.capture = self.patch(
            "slie_cpp.calibration.Calibration.capture", return_value=self.baseline
        )
        self.w = CheckpointWorker(
            self.d,
            self.base,
            self.root,
            python="unused",
            build=".",
            profile=self.profile,
            budget=1,
            batch_size=1,
            evaluate=self.evaluate,
            assessment=self.assessment,
            calibration=Calibration(self.base, ("sample",), "public"),
        )

        def fit(root, rows):
            self.assertEqual(
                rows,
                [
                    {"x": [1], "target": 2, "repair": True},
                    {"x": [3], "target": 4, "repair": False, "guard": "confidence"},
                ],
            )
            path = root / "candidate.gguf"
            path.write_bytes(b"next")
            return path

        self.w._train = Mock(side_effect=fit)
        self.credit = self.patch("slie_cpp.checkpoint_worker.CheckpointWorker._conversion_credit",
                                 return_value={"sufficient": True})

    def patch(self, name, *args, **kwargs):
        p = patch(name, *args, **kwargs)
        self.worker_patches.append(p)
        self.addCleanup(p.stop)
        return p.start()

    def open(self, **kwargs):
        pair = open_release(
            self.root / "journal", scope="local", artifacts=self.artifacts, **kwargs
        )
        self.addCleanup(pair.close)
        return pair

    def sequence_batch(self):
        self.completion_worker()
        self.d.forget(self.key)
        self.d.forget(self.guard)
        self.key = self.d.collect(replace(self.r, ids=(1, 2, 7, 8)))
        self.guard = self.d.collect(replace(self.r, ids=(3, 4, 9, 8), replay_only=True))
        self.w._train.side_effect = RuntimeError("reached fit")
        self.table = {
            2: (False, b"x"),
            7: (False, b"x"),
            8: (True, b""),
            4: (False, b"y"),
            9: (False, b"y"),
        }
        self.patch("slie_cpp.sequence_targets.pieces", return_value=self.table)
        self.traces = [
            [(2, 2, 0), (7, 5, 1), (8, 8, 0)],
            [(4, 4, 0), (9, 9, 0), (8, 8, 0)],
        ]
        self.scoring = self.patch(
            "slie_cpp.sequence_targets.scores", return_value=self.traces
        )

    def test_sequence_registration_and_role(self):
        from slie_cpp.learning_runtime import _Observation

        self.sequence_batch()
        for key in (self.key, self.guard):
            self.d.forget(key)
        tasks = [
            PublicTask("one", 3, self.r.expires, True, "local", (1, 1, 2, 7, 8)),
            PublicTask("two", 3, self.r.expires, True, "local", (1, 3, 4, 9, 8)),
        ]
        native = self.patch("slie_cpp.sequence_targets.subprocess.check_output")
        verify = Mock()
        with self.assertRaisesRegex(ValueError, "sequence budget"):
            LearningRuntime(self.w, [replace(tasks[0], canonical=(1, 1, 2))], verify)
        native.assert_not_called()
        native.return_value = "1\n3\n"
        runtime = LearningRuntime(self.w, tasks, verify)
        verify.assert_not_called()
        self.assertFalse(self.d._records)
        for i, task in enumerate(tasks):
            obs = _Observation(task, runtime._stamp(task))
            verify.return_value = replace(
                self.r, ids=task.canonical[1:], replay_only=not i
            )
            with self.assertRaisesRegex(PermissionError, "invalid repair authority"):
                runtime._verify(obs)
            self.assertFalse(self.d._records)
            verify.return_value = replace(
                self.r, ids=task.canonical[1:], replay_only=bool(i)
            )
            self.assertEqual(runtime._verify(obs), ("collected", "protected")[i])
            self.assertTrue(runtime.revoke(task.prompt))
            self.assertNotIn(task, runtime._sequence_roles)
        self.w._train.assert_not_called()

    def test_sequence_registration_revoked_during_scoring(self):
        self.sequence_batch()
        tasks = [
            PublicTask("one", 3, self.r.expires, True, "local", (1, 1, 2, 7, 8)),
            PublicTask("two", 3, self.r.expires, True, "local", (1, 3, 4, 9, 8)),
        ]
        self.patch(
            "slie_cpp.sequence_targets.subprocess.check_output", return_value="1\n3\n"
        )

        def withdraw(*args):
            self.d.forget(self.key)
            return self.traces

        self.scoring.side_effect = withdraw
        with self.assertRaisesRegex(PermissionError, "stale"):
            LearningRuntime(self.w, tasks, Mock())
        self.w._train.assert_not_called()

    def _sequence_runtime(self):
        self.sequence_batch()
        self.d.forget(self.key)
        self.d.forget(self.guard)
        header = self.assessment.encoded[0]
        roots = ((1,), (3,), (20,), (21,))
        self.assessment = replace(
            self.assessment,
            bank=Calibration(self.base, ("one", "two", "three", "four"), "public"),
            targets=(
                ("repair", 2, b"x"),
                ("repair", 4, b"y"),
                ("retention", 4, b"y"),
                ("held_out", 6, b"z"),
            ),
            encoded=(header, *roots, *(header + root for root in roots)),
            completion=Completion((b"xx", b"yy", b"yy", b"zz"), 3),
        )
        self.w._assessment = self.assessment
        self.w.manifest = self.assessment.manifest
        tasks = [
            PublicTask("one", 3, self.r.expires, True, "local", (1, 1, 2, 7, 8)),
            PublicTask("two", 3, self.r.expires, True, "local", (1, 3, 4, 9, 8)),
            PublicTask("extra", 3, self.r.expires, True, "local", (1, 10, 4, 9, 8)),
        ]
        self.patch(
            "slie_cpp.sequence_targets.subprocess.check_output",
            return_value="1\n3\n10\n",
        )
        self.scoring.side_effect = lambda _, seq, __, **kwargs: [
            self.traces[int(x != [1])] for x, y in seq
        ]
        self.w._train.side_effect = EvidenceRejected("stop at fit boundary")

        def verify(task, *args):
            return replace(self.r, ids=task.canonical[1:], replay_only=task != tasks[0])

        return LearningRuntime(self.w, tasks, verify), tasks

    def _ordered_sequence(self, order):
        runtime, tasks = self._sequence_runtime()

        async def exercise():
            runtime.start()
            try:
                for i, index in enumerate(order):
                    task = tasks[index]
                    obs = runtime.begin(
                        dict(
                            prompt=task.prompt,
                            max_tokens=3,
                            special=False,
                            temperature=0,
                        ),
                        (),
                    )
                    obs.append(b"public")
                    runtime.complete(obs)
                    async with asyncio.timeout(3):
                        while runtime._busy or not runtime.queue.empty():
                            await asyncio.sleep(0.005)
                    self.assertFalse(runtime._retry)
                    self.assertEqual(runtime.counts["errors"], 0)
                    self.assertEqual(runtime.counts["denied"], 0)
                    if i < 2:
                        self.w._train.assert_not_called()
                        self.readiness.assert_not_called()
                self.assertEqual(runtime.counts["rejected"], 1)
                self.w._train.assert_called_once()
                self.assertEqual(runtime._poll(), "idle")
                self.assertFalse(self.d._pending)
                rows = self.w._train.call_args.args[1]
                self.assertEqual(len(rows), 9)
                self.assertEqual([r["x"] for r in rows if r["repair"]], [[1, 2]])
                self.assertEqual(self.p.active_digest, self.a)
            finally:
                await runtime.close()

        asyncio.run(exercise())

    def _withdraw_panel(self, collected, index=1):
        from slie_cpp.learning_runtime import _Observation

        runtime, tasks = self._sequence_runtime()

        def collect(task):
            return runtime._verify(_Observation(task, runtime._stamp(task)))

        if collected:
            collect(tasks[index])
        self.assertTrue(runtime.revoke(tasks[index].prompt))
        for i, task in enumerate(tasks):
            if i != index:
                collect(task)
        with patch.object(self.w, "poll", wraps=self.w.poll) as poll:
            for _ in range(2):
                self.assertEqual(runtime._poll(), "idle")
            poll.assert_not_called()
        self.assertEqual(runtime.snapshot()["panel_status"], "withdrawn")
        self.assertNotIn(tasks[index], runtime._collected)
        self.assertEqual(len(self.d._records), 2)
        self.assertEqual(len(self.d._pending), int(index != 0))
        self.w._train.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)

    def test_withdraw_unobserved_required_replay(self):
        self._withdraw_panel(False)

    def test_withdraw_collected_required_replay(self):
        self._withdraw_panel(True)

    def test_withdraw_required_repair(self):
        self._withdraw_panel(True, 0)

    def test_replay_only_panel_cannot_supply_new_repair(self):
        self.sequence_batch()
        task = PublicTask("one",3,self.r.expires,True,"local",(1,1,2,7,8))
        self.patch("slie_cpp.sequence_targets.subprocess.check_output", return_value="1\n")
        self.scoring.return_value = [[(2,2,0),(7,7,0),(8,8,0)]]
        with self.assertRaisesRegex(ValueError,"verified repair and replay"):
            LearningRuntime(self.w,[task],Mock())
        self.w._train.assert_not_called()

    def test_panel_cannot_exceed_record_capacity(self):
        self._sequence_runtime()
        self.d._max_records = 2
        h = self.assessment.encoded[0]
        roots = ((1,), (3,), (20,), (21,), (31,))
        panel = replace(self.assessment,
            bank=replace(self.assessment.bank,prompts=(*self.assessment.bank.prompts,"other")),
            targets=(*self.assessment.targets,("repair",2,b"x")),
            completion=Completion((b"xx",b"yy",b"yy",b"zz",b"xx"),3),
            encoded=(h,*roots,*(h+x for x in roots)))
        with self.assertRaisesRegex(ValueError,"record_capacity"):
            CheckpointWorker(self.d,self.base,self.root,python="unused",build=".",
                profile=self.profile,budget=1,batch_size=1,evaluate=self.evaluate,
                assessment=panel,calibration=self.w.calibration)

    def _collected_sequence(self):
        from slie_cpp.learning_runtime import _Observation
        runtime, tasks = self._sequence_runtime()
        for task in tasks[:2]:
            runtime._verify(_Observation(task, runtime._stamp(task)))
        self.assertEqual(runtime.snapshot()["panel_status"], "complete")
        with self.p._lock:
            self.assertEqual(runtime.snapshot()["panel_status"], "busy")
        self.artifacts[self.b].write_bytes(b"next")
        self.p.stage(self.artifacts[self.b], expected=self.b)
        self.p.activate(parent=self.a, candidate=self.b, evidence=evidence(self.a, self.b))
        return runtime, tasks

    def _rebind_sequence(self, model, tasks, verify):
        worker = CheckpointWorker(
            self.d, model, self.root, python="unused", build=".", profile=self.profile,
            budget=1, batch_size=1, evaluate=self.evaluate, assessment=self.assessment,
            calibration=Calibration(self.base, ("sample",), "public"),
        )
        worker._train = Mock(side_effect=EvidenceRejected("stop at fit boundary"))
        return LearningRuntime(worker, tasks, verify)

    def test_stale_panel_after_switch_and_rollback(self):
        runtime, tasks = self._collected_sequence()
        records = self.d._records.copy()
        with patch.object(self.w, "poll", wraps=self.w.poll) as poll:
            self.assertEqual(runtime.snapshot()["panel_status"], "inactive_checkpoint")
            for _ in range(3):
                self.assertEqual(runtime._poll(), "idle")
            self.p.rollback(candidate=self.b)
            self.p.retire(digest=self.b)
            self.assertEqual(runtime.snapshot()["panel_status"], "inactive_checkpoint")
            self.assertEqual(runtime._poll(), "idle")
            poll.assert_not_called()
        self.assertEqual(self.d._records, records)
        restored = self._rebind_sequence(self.base, tasks, runtime.verify)
        self.assertEqual(restored.snapshot()["panel_status"], "complete")

    def test_new_parent_cannot_inherit_pending_or_replay(self):
        from slie_cpp.learning_runtime import _Observation
        prior, tasks = self._collected_sequence()
        self.p.retire(digest=self.a)
        current = self._rebind_sequence(self.artifacts[self.b], tasks, prior.verify)
        with patch.object(current.worker, "poll", wraps=current.worker.poll) as poll:
            for task in tasks[:2]:
                self.assertEqual(current.snapshot()["panel_status"], "stale_evidence")
                self.assertEqual(current._poll(), "idle")
                poll.assert_not_called()
                with self.assertRaisesRegex(PermissionError, "another checkpoint"):
                    current.worker.poll()
                poll.reset_mock()
                self.assertEqual(len(self.d._pending), 1)
                self.assertEqual(len(self.d._records), 2)
                old, _ = prior._collected[task]
                original = self.d._records[old]
                with self.assertRaisesRegex(PermissionError, "another checkpoint"):
                    self.d.collect(original)
                self.assertIs(self.d._records[old], original)
                current._verify(_Observation(task, current._stamp(task)))
                self.assertTrue(prior.revoke(task.prompt))
                self.assertEqual(self.d._records[old].checkpoint_parent, self.b)
        self.assertEqual(current.snapshot()["panel_status"], "complete")
        with self.assertRaisesRegex(EvidenceRejected, "stop at fit boundary"):
            current._poll()
        current.worker._train.assert_called_once()

    def test_failed_renewal_preserves_guard_and_repair(self):
        from slie_cpp.learning_runtime import _Observation
        prior, tasks = self._collected_sequence()
        self.p.retire(digest=self.a)
        current = self._rebind_sequence(self.artifacts[self.b], tasks, prior.verify)
        records = self.d._records.copy()
        current.verify = lambda *_: None
        self.assertEqual(current._verify(_Observation(tasks[0], current._stamp(tasks[0]))), "skipped")
        self.d._max_records = 2
        guard = records[prior._collected[tasks[1]][0]]
        with self.assertRaises(PermissionError):
            self.d._prepare_collection(replace(guard, checkpoint_parent=None, replay_only=False),
                                       verified_parent=self.b)()
        with self.assertRaises(PermissionError):
            self.d._prepare_collection(replace(guard, checkpoint_parent=None, first=2),
                                       verified_parent=self.b)()
        for key, item in records.items():
            self.assertIs(self.d._records[key], item)
        self.assertEqual(current.snapshot()["panel_status"], "stale_evidence")
        current.verify = prior.verify
        for task in tasks[:2]:
            current._verify(_Observation(task, current._stamp(task)))
        self.assertEqual(current.snapshot()["panel_status"], "complete")
        self.assertEqual(len(self.d._records), 2)
        self.assertEqual(len(self.d._pending), 1)

    def test_record_capacity_accounts_for_unrelated_queue(self):
        runtime, tasks = self._sequence_runtime()
        self.d._max_records = 3
        one = self.d.collect(replace(self.r,ids=(98,4,9,8)))
        two = self.d.collect(replace(self.r,ids=(99,4,9,8)))
        self.assertEqual(runtime.snapshot()["panel_status"], "record_capacity")
        self.assertEqual(runtime._poll(), "idle")
        self.assertEqual(list(self.d._pending), [one,two])
        self.d.forget(two)
        self.assertEqual(runtime.snapshot()["panel_status"], "waiting")

    def test_replay_prefix_capacity_blocks_before_fit(self):
        from slie_cpp.learning_runtime import _Observation
        runtime, tasks = self._sequence_runtime()
        for task in tasks[:2]:
            runtime._verify(_Observation(task, runtime._stamp(task)))
        key = self.d.collect(replace(self.r,first=22000,ids=(99,)*22000+(4,9,8),
                                     replay_only=True))
        self.assertEqual(runtime.snapshot()["panel_status"], "prefix_capacity")
        self.assertEqual(runtime._poll(), "idle")
        self.w._train.assert_not_called()
        self.assertIn(key,self.d._records)
        self.assertEqual(len(self.d._pending),1)
        self.d.forget(key)
        self.assertEqual(runtime.snapshot()["panel_status"], "complete")
        with self.assertRaisesRegex(EvidenceRejected,"stop at fit"):
            runtime._poll()

    def test_required_tasks_exceed_sequence_budget(self):
        with patch("slie_cpp.sequence_targets._MAX_DECISIONS",5):
            with self.assertRaisesRegex(ValueError,"decision_capacity"):
                self._sequence_runtime()
        self.scoring.assert_not_called()
        self.w._train.assert_not_called()

    def test_optional_tasks_only_charge_when_collected(self):
        from slie_cpp.learning_runtime import _Observation
        with patch("slie_cpp.sequence_targets._MAX_DECISIONS",6):
            runtime, tasks = self._sequence_runtime()
            self.assertEqual(runtime.snapshot()["panel_status"], "waiting")
            for task in tasks[:2]:
                runtime._verify(_Observation(task, runtime._stamp(task)))
            self.assertEqual(runtime.snapshot()["panel_status"], "complete")
            runtime._verify(_Observation(tasks[2],runtime._stamp(tasks[2])))
            self.assertEqual(runtime.snapshot()["panel_status"], "decision_capacity")
            self.assertEqual(runtime._poll(),"idle")
            self.w._train.assert_not_called()

    def test_panel_expiry(self):
        runtime, tasks = self._sequence_runtime()
        with patch(
            "slie_cpp.learning_runtime.time.time", return_value=tasks[1].expires
        ):
            self.assertEqual(runtime.snapshot()["panel_status"], "expired")
            self.assertEqual(runtime._poll(), "idle")

    def test_optional_withdrawal_keeps_authorized_panel(self):
        from slie_cpp.learning_runtime import _Observation

        runtime, tasks = self._sequence_runtime()
        self.assertTrue(runtime.revoke(tasks[2].prompt))
        self.assertEqual(runtime.snapshot()["panel_status"], "waiting")
        for task in tasks[:2]:
            runtime._verify(_Observation(task, runtime._stamp(task)))
        self.assertEqual(runtime.snapshot()["panel_status"], "complete")
        with self.assertRaisesRegex(EvidenceRejected, "stop at fit"):
            runtime._poll()
        self.w._train.assert_called_once()
        self.assertEqual(runtime._poll(), "idle")

    def test_other_panel_pending_does_not_displace_required_repair(self):
        from slie_cpp.learning_runtime import _Observation

        runtime, tasks = self._sequence_runtime()
        unrelated = self.d.collect(replace(self.r, ids=(99, 4, 9, 8)))
        for task in tasks[:2]:
            runtime._verify(_Observation(task, runtime._stamp(task)))
        self.assertEqual(runtime.snapshot()["panel_status"], "complete")
        with self.assertRaisesRegex(EvidenceRejected, "stop at fit"):
            runtime._poll()
        self.w._train.assert_called_once()
        self.assertEqual(list(self.d._pending), [unrelated])
        self.assertEqual(runtime._poll(), "idle")

    def test_existing_verified_replay_is_eligible_only_for_exact_sequence(self):
        from slie_cpp.learning_runtime import _Observation

        runtime, tasks = self._sequence_runtime()
        repair, required, _ = tasks
        runtime._verify(_Observation(repair, runtime._stamp(repair)))
        wrong = self.d.collect(replace(self.r, ids=(3, 4, 7, 8), replay_only=True))
        self.assertEqual(runtime.snapshot()["panel_status"], "waiting")
        self.assertEqual(runtime._poll(), "idle")
        self.d.forget(wrong)
        self.d.collect(replace(self.r, ids=required.canonical[1:], replay_only=True))
        self.assertEqual(runtime.snapshot()["panel_status"], "complete")
        with self.assertRaisesRegex(EvidenceRejected, "stop at fit"):
            runtime._poll()
        self.w._train.assert_called_once()

    def test_required_replay_last(self):
        self._ordered_sequence((0, 2, 1))

    def test_repair_last(self):
        self._ordered_sequence((1, 2, 0))

    def test_optional_replay_first_then_repair(self):
        self._ordered_sequence((2, 0, 1))

    def test_optional_replay_first_then_required_replay(self):
        self._ordered_sequence((2, 1, 0))

    def test_sequence_training(self):
        self.sequence_batch()
        with self.assertRaisesRegex(RuntimeError, "reached fit"):
            self.w.poll()
        rows = self.w._train.call_args.args[1]
        self.assertEqual(
            [r["x"] for r in rows], [[1], [1, 2], [1, 2, 7], [3], [3, 4], [3, 4, 9]]
        )
        self.assertEqual([r["target"] for r in rows], [2, 7, 8, 4, 9, 8])
        self.assertEqual(
            [r.get("guard") for r in rows], ["confidence", None] + ["confidence"] * 4
        )
        self.assertIsNone(self.w.poll())

    def test_alignment_marks_only_verified_response_roots(self):
        self.sequence_batch()
        self.w._align_native = True
        with self.assertRaisesRegex(RuntimeError, "reached fit"):
            self.w.poll()
        rows = self.w._train.call_args.args[1]
        self.assertEqual([r.get("response_length") for r in rows],
                         [3, None, None, 3, None, None])

    def test_missing_exported_stop_vetoes_aligned_sequence(self):
        self.sequence_batch()
        self.w._align_native = True
        self.w._train.side_effect = None
        with patch("slie_cpp.projection_preview.verify_export",return_value=False) as check:
            with self.assertRaisesRegex(PlanningRejected,"incomplete response"):
                self.w.poll()
        check.assert_called_once()
        self.assertFalse(self.d._training)

    def test_sequence_revoked_during_native_scoring(self):
        self.sequence_batch()

        def revoke(*_):
            self.d.forget(self.guard)
            return self.traces

        self.scoring.side_effect = revoke
        with self.assertRaises(PermissionError):
            self.w.poll()
        self.w._train.assert_not_called()
        self.assertFalse(self.d._training)

    def test_schedule_role_flip_blocks_fit(self):
        self.sequence_batch()
        # The overall trace still fails, but one guard changes into a repair.
        serial = [self.traces[0][:2] + [(8, 4, 1)], self.traces[1]]
        self.scoring.side_effect = [self.traces, serial]
        with self.assertRaisesRegex(PermissionError, "schedule-dependent"):
            self.w.poll()
        self.w._train.assert_not_called()
        self.assertFalse(self.d._training)

    def test_sequence_wrong_answer(self):
        self.sequence_batch()
        self.table[7] = (False, b"z")
        with self.assertRaisesRegex(PermissionError, "frozen repair"):
            self.w.poll()
        self.scoring.assert_not_called()

    def test_sequence_replay_missed_stop(self):
        self.sequence_batch()
        self.traces[1][-1] = (8, 1, 0)
        with self.assertRaisesRegex(PermissionError, "sequence role"):
            self.w.poll()
        self.w._train.assert_not_called()

    def test_sequence_already_correct(self):
        self.sequence_batch()
        self.traces[0][1] = (7, 7, 0)
        with self.assertRaisesRegex(PermissionError, "sequence role"):
            self.w.poll()
        self.w._train.assert_not_called()

    def test_sequence_calibration_collision(self):
        self.sequence_batch()
        self.w._encoded += ((1, 2, 7),)
        with self.assertRaisesRegex(PermissionError, "overlap"):
            self.w.poll()
        self.w._train.assert_not_called()

    def test_sequence_held_out_collision(self):
        self.sequence_batch()
        encoded = list(self.assessment.encoded)
        encoded[3] = (3, 4)
        encoded[6] = encoded[0] + encoded[3]
        self.w._assessment = replace(self.assessment, encoded=tuple(encoded))
        self.w.manifest = self.w._assessment.manifest
        with self.assertRaisesRegex(PermissionError, "overlap"):
            self.w.poll()
        self.w._train.assert_not_called()

    def test_sequence_competing_root(self):
        self.sequence_batch()
        self.d.collect(replace(self.r, ids=(1, 2, 5, 8), first=2, replay_only=True))
        with self.assertRaisesRegex(PermissionError, "overlap"):
            self.w.poll()
        self.w._train.assert_not_called()

    def test_sequence_nested_unrelated_continuation(self):
        self.sequence_batch()
        self.w._encoded += ((1, 999),)
        with self.assertRaisesRegex(PermissionError, "nested sequence overlap"):
            self.w.poll()
        self.w._train.assert_not_called()

    def completion_worker(self, *, wrong=False):
        self.assessment = replace(
            self.assessment, completion=Completion((b"xx", b"yy", b"zz"), 3)
        )
        self.w._assessment = self.assessment
        self.w.manifest = self.assessment.manifest
        self.measure.side_effect = lambda *args, **kwargs: _MEASURE(
            self.assessment, *args, **kwargs
        )

        def capture(path, *args):
            candidate = path != self.base
            responses = []
            for i, piece in enumerate((b"x", b"y", b"z"), 1):
                ok = candidate or i == 2
                first = piece if ok else b"?"
                suffix = b"!" if wrong and candidate and i == 2 else piece
                responses.append(
                    (
                        (2 * i if ok else 7, 8, 9),
                        (first, suffix, b""),
                        "stop",
                        first + suffix,
                        True,
                    )
                )
            return {"plain": responses, "cached": responses}

        self.patch("slie_cpp.evaluation.checkpoint.capture", side_effect=capture)
        report = json.loads(self.ev.report)
        report["first_token"] = report["results"]
        report["inputs"] = digest(self.w.manifest)
        body = json.dumps(report).encode()
        self.evaluate.return_value = ReleaseEvidence(
            body, digest(body), self.w.manifest
        )

    def coverage_fixture(self, labels, minimums):
        reviewer = self.review_fixture()
        a = self.assessment
        h = a.encoded[0]
        self.assessment = replace(
            a,
            bank=replace(a.bank, prompts=(*a.bank.prompts, "four")),
            targets=(*a.targets, ("retention", 8, b"w")),
            encoded=(*a.encoded[:4], (22,), *a.encoded[4:], h + (22,)),
            completion=Completion((b"xx", b"yy", b"zz", b"ww"), 3),
            retention_domains=labels,
            domain_minimums=minimums,
        )
        self.w._assessment = self.assessment
        self.w.manifest = self.assessment.manifest
        self.w.evaluate = replace(
            reviewer, assessment=self.assessment, manifest=self.w.manifest
        )
        self.readiness.side_effect = _READINESS

        def capture(path, *args):
            good = [
                ((2 * i, 9), (token, token), "stop", token * 2, True)
                for i, token in enumerate((b"x", b"y", b"z", b"w"), 1)
            ]
            plain = good.copy()
            if path == self.base:
                good[0] = good[2] = ((7,), (b"?",), "stop", b"?", True)
                plain = good.copy()
                plain[3] = ((8, 9), (b"w", b"!"), "stop", b"w!", True)
            return {"plain": plain, "cached": good}

        self.patch("slie_cpp.evaluation.checkpoint.capture", side_effect=capture)

    def test_matched_instruction_worker_and_reviewer(self):
        from slie_cpp.evaluation.instructions import InstructionPair

        self.assessment = replace(
            self.assessment,
            bank=replace(self.assessment.bank, prompts=("one", "keep 45", "change 45")),
            completion=Completion((b"xx", b"yy", b"zz"), 3),
            instruction_pairs=(InstructionPair(0, 0, "45"),),
        )
        self.review_fixture()
        self.readiness.side_effect = _READINESS
        self.assertEqual(self.w.poll(), self.b)
        self.assertEqual(self.measure.call_count, 2)
        stats = self.w.last_assessment["instruction_pairs"]
        self.assertEqual(stats["parent"]["catalog"]["both_correct"], 1)
        self.assertNotIn(b"keep 45", self.w.manifest)

    def test_matched_instruction_refuses_unprotected_control(self):
        from slie_cpp.evaluation.instructions import InstructionPair

        self.coverage_fixture(("code", "code"), (("code", 1),))
        self.assessment = replace(
            self.assessment,
            bank=replace(self.assessment.bank, prompts=("one", "keep", "change 45", "keep 45")),
            instruction_pairs=(InstructionPair(1, 0, "45"),),
        )
        self.w._assessment = self.assessment
        self.w.manifest = self.assessment.manifest
        self.w.evaluate = replace(self.w.evaluate, assessment=self.assessment, manifest=self.w.manifest)
        with self.assertRaises(AssessmentInfeasible):
            self.w.poll()
        self.w._train.assert_not_called()
        self.assertEqual(self.w.last_readiness["instruction_pairs"]["parent"]["plain"]["control_correct"], 0)
        self.artifacts[self.b].write_bytes(b"next")
        replay, evidence = self.w.evaluate.replay(self.base, self.artifacts[self.b], 1)
        self.assertIsNone(evidence)
        self.approver.assert_not_called()
        self.assertFalse(replay["passed"])
        relaxed = replace(self.assessment, instruction_pairs=None)
        self.assertTrue(_MEASURE(relaxed, ".", (self.base, self.a), (self.artifacts[self.b], self.b))["passed"])

    def test_weak_written_domain_blocks_fit_even_when_pooled_passes(self):
        self.coverage_fixture(("code", "code"), (("code", 2),))
        with self.assertRaises(AssessmentInfeasible):
            self.w.poll()
        self.w._train.assert_not_called()
        self.assertEqual(
            self.w.last_readiness["domain_shortfalls"],
            [
                ["complete", role, "plain", "code", 1, 2]
                for role in ("original", "parent")
            ],
        )
        self.assertFalse(self.artifacts[self.b].exists())

    def test_empty_domain_blocks_fit_and_standalone_review(self):
        self.coverage_fixture(("code", "units"), (("units", 1),))
        with self.assertRaises(AssessmentInfeasible):
            self.w.poll()
        self.w._train.assert_not_called()
        self.artifacts[self.b].write_bytes(b"next")
        replay, evidence = self.w.evaluate.replay(self.base, self.artifacts[self.b], 1)
        self.assertIsNone(evidence)
        self.approver.assert_not_called()
        self.assertFalse(replay["passed"])
        self.assertEqual(
            replay["domain_shortfalls"], self.w.last_readiness["domain_shortfalls"]
        )
        self.assertEqual(replay["domain_shortfalls"][0][-3:], ["units", 0, 1])
        relaxed = replace(self.assessment, domain_minimums=None)
        self.assertTrue(
            _MEASURE(
                relaxed, ".", (self.base, self.a), (self.artifacts[self.b], self.b)
            )["passed"]
        )
        with self.assertRaisesRegex(PermissionError, "coverage verdict"):
            self.assessment.check_domain_evidence(dict(replay, passed=True))

    def test_minimum_at_boundary_allows_review(self):
        self.assessment = replace(
            self.assessment, retention_domains=("code",), domain_minimums=(("code", 1),)
        )
        self.review_fixture()
        self.readiness.side_effect = _READINESS
        self.assertEqual(self.w.poll(), self.b)
        self.assertEqual(self.w.last_readiness["domain_shortfalls"], [])
        self.assertEqual(self.measure.call_count, 2)

    def test_domain_evidence_survives_complete_answer_veto(self):
        self.assessment = replace(self.assessment, retention_domains=("coding",))
        self.completion_worker(wrong=True)
        self.readiness.side_effect = _READINESS
        with self.assertRaises(AssessmentRejected):
            self.w.poll()
        self.evaluate.assert_not_called()
        self.assertEqual(
            self.w.last_readiness["retention_domains"]["complete"]["parent"]["plain"][
                "coding"
            ]["coverage"],
            "single",
        )
        raw = self.p._journal.db.execute(
            "SELECT counts FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
        fields = json.loads(raw)["retention_domains"]
        self.assertEqual(
            fields["first_token"]["original"]["plain"]["coding"]["kept"], 1
        )
        self.assertEqual(fields["complete"]["original"]["plain"]["coding"]["losses"], 1)
        self.assertEqual(fields, self.w.last_assessment["retention_domains"])
        self.assertNotIn("yy", raw)

    def test_domain_results_reach_approver_and_are_checked(self):
        self.assessment = replace(self.assessment, retention_domains=("coding",))
        self.review_fixture()
        self.assertEqual(self.w.poll(), self.b)
        fields = json.loads(self.approver.call_args.args[0].measurements)[
            "retention_domains"
        ]
        self.assertEqual(fields["complete"]["parent"]["catalog"]["coding"]["kept"], 1)
        self.assertEqual(self.measure.call_count, 2)

    def test_reviewer_rejects_fabricated_domain_scores(self):
        self.assessment = replace(self.assessment, retention_domains=("coding",))
        reviewer = self.review_fixture()
        self.artifacts[self.b].write_bytes(b"next")

        def changed(*args, **kwargs):
            report = _MEASURE(self.assessment, *args, **kwargs)
            report.pop("retention_domains")
            return report

        self.measure.side_effect = changed
        with self.assertRaisesRegex(PermissionError, "domain evidence"):
            reviewer.replay(self.base, self.artifacts[self.b], 1)
        self.approver.assert_not_called()

    def test_full_answer_regression_blocks_before_approval(self):
        self.completion_worker(wrong=True)
        with self.assertRaises(AssessmentRejected):
            self.w.poll()
        self.evaluate.assert_not_called()
        self.assertFalse(self.artifacts[self.b].exists())
        self.assertEqual(self.p.active_digest, self.a)
        raw = self.p._journal.db.execute(
            "SELECT counts FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
        counts = json.loads(raw)
        self.assertEqual(
            counts["first_token"]["parent"]["plain"]["retention"]["losses"], 0
        )
        self.assertEqual(counts["parent"]["plain"]["retention"]["losses"], 1)
        self.assertNotIn("yy", raw)

    def test_full_answer_requires_independent_start_scores(self):
        self.completion_worker()
        report = json.loads(self.evaluate.return_value.report)
        report["first_token"]["catalog"]["repair"] = [[True, True]]
        body = json.dumps(report).encode()
        self.evaluate.return_value = ReleaseEvidence(
            body, digest(body), self.w.manifest
        )
        with self.assertRaisesRegex(EvidenceRejected, "disagrees"):
            self.w.poll()
        self.assertFalse(self.artifacts[self.b].exists())

    def review_fixture(self):
        self.completion_worker()
        self.authority = Mock(return_value=True)
        self.approver = Mock(side_effect=self.fixture_approval)
        bank = Calibration(
            self.base, ("shadow",), "public", continuation=Continuation(3, "line")
        )
        encoded = ((7,) * 64, (44,), (7,) * 64 + (44,))
        encode = self.encode.side_effect
        self.encode.side_effect = lambda source, *args: (
            encoded if source is bank else encode(source, *args)
        )
        self.shadow_answer = _Response((8, 9), (b"word", b"\n"), None, True)
        self.shadow_capture = Mock(
            return_value={
                mode: [self.shadow_answer] for mode in ("plain", "cached", "header")
            }
        )

        def capture(source, *args, **kwargs):
            return (self.shadow_capture if source is bank else self.capture)(
                *args, **kwargs
            )

        self.patch("slie_cpp.calibration.Calibration.capture", new=capture)
        self.w.evaluate = IndependentReview(
            shadow=ShadowPanel.freeze(bank, Path("."), self.a),
            assessment=self.assessment,
            manifest=self.w.manifest,
            build=Path("."),
            parent=self.a,
            scope="local",
            generation=1,
            expires=int(self.r.expires),
            authorize=self.authority,
            approve=self.approver,
        )
        return self.w.evaluate

    def fixture_approval(self, request):
        # Fake engines and test artifacts only. No production release authority.
        raw = request.report(
            consent=True, redacted=True, independent=True, shadow_passed=True
        )
        return ReleaseEvidence(raw, digest(raw), request.inputs)

    def configure_paired_replay(self):
        self.w._paired_replay = True
        header = self.encoding[0]
        encoded = (header,(1,),(3,),header+(1,),header+(3,))
        self.p._live.engine.repair_bytes = lambda ids: b"one" if ids==(1,) else b"fixture"
        previous = self.encode.side_effect
        self.encode.side_effect = lambda bank,*args: (
            encoded if bank.prompts==("one","fixture") else previous(bank,*args))
        self.replay_baseline = {k:[(9,b"?"),(4,b"y")] for k in ("plain","header","cached")}
        self.replay_edited = dict(self.replay_baseline)
        def capture(path, ids, *args, **kwargs):
            if ids != encoded:
                return self.baseline
            return self.replay_baseline if path==self.base else self.replay_edited
        self.capture.side_effect = capture
        self.audit.return_value = {"confidence": dict(count=1,lost=[],passed=True,mean_nll_increase=0.)}
        prior = self.w._train.side_effect
        def fit(root, rows):
            self.assertEqual(rows[-1], dict(x=list(encoded[-1]),target=4,repair=False,guard="confidence"))
            return prior(root, rows[:-1])
        self.w._train.side_effect = fit

    def test_cached_only_complete_gain_requires_full_grant_after_restart(self):
        self._restart_opposite_gains(b"x", False)

    def test_cached_only_complete_gain_accepts_single_piece_with_stop(self):
        self._restart_opposite_gains(b"xx\n", True)

    def _restart_opposite_gains(self, first_piece, eligible):
        # The two repairs earn complete answers in opposite contexts.
        h = self.assessment.encoded[0]
        roots = ((1,), (3,), (20,), (21,))
        self.assessment = replace(self.assessment,
            bank=replace(self.assessment.bank, prompts=("one","fixture","two","three")),
            encoded=(h,*roots,*(h+x for x in roots)),
            targets=(("repair",2,first_piece),("repair",4,b"y\n"),*self.assessment.targets[1:]),
            completion=Completion((b"xx",b"y",b"y",b"z"),3,"line"))
        raw = self.assessment.manifest
        report = json.loads(self.ev.report)
        report["inputs"] = digest(raw)
        report["results"]["plain"]["repair"] = [[False,False],[False,True]]
        report["results"]["catalog"]["repair"] = [[False,True],[False,False]]
        report["first_token"] = report["results"]
        body = json.dumps(report).encode()
        self.artifacts[self.b].write_bytes(b"next")
        self.p.stage(self.artifacts[self.b],expected=self.b)
        self.p.activate(parent=self.a,candidate=self.b,evidence=ReleaseEvidence(body,digest(body),raw))
        self.p.close()
        pair = self.open()
        pair.retire(digest=self.a)
        d = Deployment(pair,"local",mode="auto")
        d.collect(self.r)
        d.collect(replace(self.r,ids=(3,4),replay_only=True))
        pair._live.engine.repair_bytes = lambda ids: b"one" if ids==(1,) else b"fixture"
        self.configure_paired_replay()
        for mode in ("cached","header"):
            self.replay_baseline[mode] = [(2,first_piece),(9,b"?")]
        self.replay_baseline["plain"] = [(9,b"?"),(4,b"y\n")]
        self.replay_edited = self.replay_baseline
        worker = CheckpointWorker(d,self.artifacts[self.b],self.root,python="unused",
            build=".",profile=self.profile,budget=1,batch_size=1,evaluate=self.evaluate,
            assessment=self.assessment,calibration=self.w.calibration,paired_replay=True)
        worker._train = Mock(side_effect=RuntimeError("stop before fit"))
        if eligible:
            with self.assertRaisesRegex(RuntimeError, "stop before fit"):
                worker.poll()
            rows = worker._train.call_args.args[1]
            self.assertEqual(rows[-1],dict(x=list(h+(1,)),target=2,guard="confidence",repair=False))
            self.assertTrue(rows[0]["repair"])
        else:
            with self.assertRaisesRegex(PlanningRejected,"paired replay") as caught:
                worker.poll()
            self.assertIn("incomplete prefixed demonstration grant", str(caught.exception.__cause__))
            worker._train.assert_not_called()
        self.assertEqual(pair.active_digest,self.b)

    def test_parent_cache_disagreement_blocks_before_training(self):
        self.configure_paired_replay()
        self.replay_baseline["cached"] = [(5, b"other")]
        with self.assertRaisesRegex(PlanningRejected, "paired replay"):
            self.w.poll()
        self.w._train.assert_not_called()
        self.evaluate.assert_not_called()
        self.assertEqual(self.p._journal.db.execute(
            "SELECT action, reviewed FROM history JOIN rejected_batches ON history.id=history_id"
        ).fetchall(), [("replay_infeasible", None)])

    def test_cached_only_replay_loss_vetoes_before_approval(self):
        self.configure_paired_replay()
        self.replay_edited.update(cached=[(9,b"?"),(5,b"z")],header=[(9,b"?"),(5,b"z")])
        with self.assertRaisesRegex(EvidenceRejected, "cached replay"):
            self.w.poll()
        self.assertEqual(self.audit.call_count,2)
        self.assertEqual([len(c.args[2]) for c in self.audit.call_args_list],[2,1])
        self.evaluate.assert_not_called()
        self.measure.assert_not_called()
        self.assertFalse(self.artifacts[self.b].exists())
        self.assertEqual(self.p.active_digest,self.a)
        action, report = self.p._journal.db.execute(
            "SELECT action,counts FROM history ORDER BY id DESC LIMIT 1").fetchone()
        self.assertEqual(action,"reject_replay_context")
        self.assertEqual(json.loads(report)["losses"], {"plain":0,"cached":1})
        self.assertNotIn("fixture",report)

    def test_paired_replay_preserves_ordinary_approval_checks(self):
        self.configure_paired_replay()
        self.assertEqual(self.w.poll(),self.b)
        self.assertTrue(self.w.last_replay_context["passed"])
        self.evaluate.assert_called_once()
        self.measure.assert_called_once()

    def test_prefixed_confidence_drift_is_separate(self):
        self.configure_paired_replay()
        self.audit.side_effect = [self.audit.return_value,
            {"confidence":dict(count=1,lost=[],passed=False,mean_nll_increase=.03)}]
        with self.assertRaisesRegex(EvidenceRejected,"prefixed replay guard"):
            self.w.poll()
        self.evaluate.assert_not_called()
        report = self.p._journal.db.execute(
            "SELECT counts FROM history ORDER BY id DESC LIMIT 1").fetchone()[0]
        self.assertEqual(json.loads(report)["stage"],"prefixed_replay")

    def test_parent_shadow_cutoff_prevents_fit(self):
        reviewer = self.review_fixture()
        self.shadow_capture.return_value["plain"] = [
            replace(self.shadow_answer, stopped=False, finish="length")]
        with self.assertRaisesRegex(ShadowRejected, "parent shadow"):
            self.w.poll()
        self.w._train.assert_not_called()
        self.readiness.assert_not_called()
        self.approver.assert_not_called()
        self.shadow_capture.assert_called_once()
        action, inputs, candidate, report = self.p._journal.db.execute(
            "SELECT action, inputs, reviewed, counts FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertEqual((action, inputs, candidate), ("shadow_infeasible", reviewer.shadow_id, None))
        self.assertEqual(json.loads(report)["cutoffs"]["plain"], 1)
        self.assertNotIn("word", report)

    def test_parent_shadow_revocation_before_fit(self):
        self.review_fixture()
        self.authority.return_value = False
        with self.assertRaises(PermissionError):
            self.w.poll()
        self.shadow_capture.assert_not_called()
        self.w._train.assert_not_called()
        self.assertIsNone(self.w.last_shadow_preflight)

    def test_shadow_drift_blocks_approval(self):
        self.review_fixture()
        baseline = self.shadow_capture.return_value
        changed = replace(self.shadow_answer, pieces=(b"word", b"changed"))
        self.shadow_capture.side_effect = [baseline, baseline, {**baseline, "plain": [changed]}]
        with self.assertRaises(ShadowRejected):
            self.w.poll()
        self.approver.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)
        action, counts = self.p._journal.db.execute(
            "SELECT action,counts FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertEqual(action, "reject_shadow")
        self.assertEqual(json.loads(counts)["changes"]["plain"], 1)
        self.assertNotIn("word", counts)

    def test_shadow_cannot_overlap_existing_banks(self):
        review = self.review_fixture()
        shadow = replace(review.shadow, encoded=self.encoding)
        self.w.evaluate = replace(review, shadow=shadow)
        with self.assertRaisesRegex(PermissionError, "shadow input overlap"):
            self.w.poll()
        self.w._train.assert_not_called()
        with self.assertRaisesRegex(PermissionError, "shadow input overlap"):
            replace(
                review,
                shadow=replace(shadow, encoded=((7,) * 64, (1,), (7,) * 64 + (1,))),
            )

    def test_approval_cannot_substitute_shadow_report(self):
        self.review_fixture()

        def change(request):
            fields = json.loads(request.fields)
            fields["shadow_digest"] = self.a
            return self.fixture_approval(
                replace(request, fields=json.dumps(fields).encode())
            )

        self.approver.side_effect = change
        with self.assertRaisesRegex(PermissionError, "disagrees"):
            self.w.poll()
        self.assertEqual(self.p.active_digest, self.a)

    def test_unattainable_retention_before_training(self):
        self.completion_worker()
        self.readiness.side_effect = _READINESS
        responses = [((7,), (b"?",), "stop", b"?", True)] * 3
        self.patch(
            "slie_cpp.evaluation.checkpoint.capture",
            return_value={"plain": responses, "cached": responses},
        )
        with self.assertRaises(AssessmentInfeasible):
            self.w.poll()
        self.assertIsNone(self.w.poll())
        self.w._train.assert_not_called()
        self.measure.assert_not_called()
        self.evaluate.assert_not_called()
        self.assertEqual(len(self.w.last_readiness["blockers"]), 8)
        self.p.close()
        p = self.open()
        self.assertEqual(p.active_digest, self.a)
        self.assertEqual(p.release_generation, 1)
        action, reviewed, inputs, raw = p._journal.db.execute(
            "SELECT action,reviewed,inputs,counts FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertEqual(
            (action, reviewed, inputs),
            ("assessment_infeasible", None, digest(self.w.manifest)),
        )
        self.assertEqual(json.loads(raw), self.w.last_readiness)
        self.assertNotIn("?", raw)

    def test_revoked_during_readiness(self):
        def withdraw(*args, **kwargs):
            self.d.forget(self.guard)
            return {"passed": True, "inputs": digest(self.w.manifest)}

        self.readiness.side_effect = withdraw
        with self.assertRaises(PermissionError):
            self.w.poll()
        self.w._train.assert_not_called()
        self.assertIsNone(self.w.last_readiness)

    def test_independent_replay_restart_and_rollback(self):
        self.review_fixture()
        self.readiness.side_effect = _READINESS
        self.assertEqual(self.w.poll(), self.b)
        self.assertEqual(self.measure.call_count, 2)
        self.approver.assert_called_once()
        request = self.approver.call_args.args[0]
        self.assertEqual(json.loads(request.measurements), self.w.last_assessment)
        self.assertTrue(json.loads(request.shadow)["passed"])
        counts = self.p._journal.db.execute(
            "SELECT counts FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
        self.assertEqual(json.loads(counts)["shadow_digest"], digest(request.shadow))
        with self.assertRaises(PermissionError):
            request.report(
                consent=True, redacted=True, independent=True, shadow_passed=False
            )
        self.p.close()
        p = self.open()
        self.assertEqual(p.active_digest, self.b)
        p.rollback(candidate=self.b)
        p.close()
        self.assertEqual(self.open().active_digest, self.a)

    def test_first_token_review_and_rejected_replay(self):
        review = self.review_fixture()
        panel = replace(self.assessment, completion=None)
        review = replace(review, assessment=panel, manifest=panel.manifest)
        self.measure.side_effect = lambda *args, **kw: _MEASURE(panel, *args, **kw)
        candidate = self.root / "next"
        candidate.write_bytes(b"next")

        def capture(path, *args, **kwargs):
            answers = [(2, b"x"), (4, b"y"), (6, b"z")]
            if path == self.base:
                answers = [(7, b"?"), (4, b"y"), (7, b"?")]
            return {"plain": answers, "cached": answers}

        self.capture.side_effect = capture
        evidence = review(self.base, candidate, 1)
        self.assertNotIn("first_token", json.loads(evidence.report))
        self.approver.assert_called_once()
        self.capture.side_effect = lambda *args, **kwargs: capture(self.base)
        self.assertIsNone(review(self.base, candidate, 1))
        self.approver.assert_called_once()

    def test_wrong_review_scope_blocks_fit(self):
        self.w.evaluate = replace(self.review_fixture(), scope="elsewhere")
        with self.assertRaisesRegex(PermissionError, "review policy"):
            self.w.poll()
        self.w._train.assert_not_called()
        self.approver.assert_not_called()

    def test_revoke_during_independent_replay(self):
        self.review_fixture()

        def withdraw():
            self.d.forget(self.guard)
            return True

        self.authority.side_effect = withdraw
        with self.assertRaises(PermissionError):
            self.w.poll()
        self.approver.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)

    def test_original_measurement_disagreement_blocks_approval(self):
        self.review_fixture()
        measure = self.measure.side_effect

        def replay(*args, **kwargs):
            result = measure(*args, **kwargs)
            if self.measure.call_count == 2:
                result["comparisons"]["original"]["plain"]["retention"] = [
                    [False, True]
                ]
            return result

        self.measure.side_effect = replay
        with self.assertRaisesRegex(PermissionError, "measurements disagree"):
            self.w.poll()
        self.approver.assert_not_called()

    def test_review_rejects_stale_or_unbound_policy(self):
        review = self.review_fixture()
        with self.assertRaises(ValueError):
            replace(review, manifest=b"{}")
        with self.assertRaises(ValueError):
            replace(review, parent=self.b)
        for policy, generation in (
            (review, True),
            (review, 2),
            (replace(review, expires=1), 1),
            (review, 0),
        ):
            with self.assertRaises(PermissionError):
                policy(self.base, self.root / "missing", generation)
        self.measure.assert_not_called()
        self.approver.assert_not_called()

    def test_review_disagreement_and_revocation(self):
        review = self.review_fixture()
        path = self.root / "next"
        path.write_bytes(b"next")

        def change(request):
            approved = self.fixture_approval(request)
            report = json.loads(approved.report)
            report["expires"] += 10
            raw = json.dumps(report).encode()
            return ReleaseEvidence(raw, digest(raw), request.inputs)

        self.approver.side_effect = change
        with self.assertRaisesRegex(PermissionError, "disagrees"):
            review(self.base, path, 1)
        self.approver.side_effect = lambda req: replace(
            self.fixture_approval(req), approved_sha256=self.a
        )
        with self.assertRaisesRegex(PermissionError, "identity"):
            review(self.base, path, 1)

        def change_model(request):
            path.write_bytes(b"replaced")
            return self.fixture_approval(request)

        self.approver.side_effect = change_model
        with self.assertRaisesRegex(PermissionError, "artifact"):
            review(self.base, path, 1)
        path.write_bytes(b"next")

        def revoke(request):
            self.authority.return_value = False
            return self.fixture_approval(request)

        self.approver.side_effect = revoke
        with self.assertRaisesRegex(PermissionError, "stale"):
            review(self.base, path, 1)
        self.assertEqual(self.p.active_digest, self.a)

    def test_review_withheld_after_successful_replay(self):
        self.review_fixture()
        self.approver.side_effect = None
        self.approver.return_value = None
        with self.assertRaisesRegex(EvidenceRejected, "missing independent"):
            self.w.poll()
        self.approver.assert_called_once()
        self.assertEqual(self.p.active_digest, self.a)
        self.assertFalse(self.artifacts[self.b].exists())

        self.assertEqual(self.p._journal.db.execute(
            "SELECT count(*) FROM rejected_batches").fetchone()[0], 0)

    def test_terminal_refusal_after_independent_replay(self):
        self.review_fixture()
        self.approver.side_effect = None
        self.approver.return_value = ReviewDecision.REJECT
        with self.assertRaisesRegex(EvidenceRejected, "declined"):
            self.w.poll()
        self.assertEqual(self.p._journal.db.execute(
            "SELECT action,reviewed FROM history JOIN rejected_batches ON history.id=history_id"
        ).fetchall(), [("reject_review", self.b)])
        self.assertEqual(self.p.active_digest, self.a)
        self.assertFalse(self.artifacts[self.b].exists())

    def test_reviewer_revoked_before_refusal_cannot_write_veto(self):
        self.review_fixture()
        def revoke(request):
            self.authority.return_value = False
            return ReviewDecision.REJECT
        self.approver.side_effect = revoke
        with self.assertRaises(PermissionError):
            self.w.poll()
        self.assertEqual(self.p._journal.db.execute(
            "SELECT count(*) FROM rejected_batches").fetchone()[0], 0)

    def test_temporary_reviewer_error_does_not_block_new_attempt(self):
        self.evaluate.side_effect = EvidenceRejected("offline")
        with self.assertRaisesRegex(EvidenceRejected, "offline"):
            self.w.poll()
        self.restart_worker()
        self.assertEqual(self.w.poll(), self.b)

    def test_full_answer_activation_and_rollback(self):
        self.completion_worker()
        self.assertEqual(self.w.poll(), self.b)
        self.p.close()
        p = self.open()
        self.assertEqual(p.active_digest, self.b)
        p.rollback(candidate=self.b)
        self.assertEqual(p.active_digest, self.a)

    def test_unmeasured_execution_rejected_before_fit(self):
        layout = self.p._live.engine.model_layout()
        for activation, kv in ((False, True), (True, False), (False, False)):
            layout.cpu_q8, layout.cpu_fp32_kv = activation, kv
            with self.assertRaisesRegex(PermissionError, "execution"):
                self.continuation_worker()
        self.w._train.assert_not_called()

    def test_wrong_staged_execution_is_discarded(self):
        self.p._config["q8"] = False
        with self.assertRaisesRegex(PermissionError, "execution"):
            self.w.poll()
        self.assertEqual(self.p._state, "single")
        self.assertEqual(self.p.active_digest, self.a)
        self.assertFalse(self.artifacts[self.b].exists())
        self.assertEqual(self.p.release_generation, 1)

    def _expire_at_commit(self, deadline):
        evaluate = self.p._journal.evaluate
        now = time.time()

        def delayed(*args, **kwargs):
            nonlocal now
            result = evaluate(*args, **kwargs)
            self.assertLess(deadline, result[2])
            now = deadline
            return result

        with patch.object(self.p._journal, "evaluate", side_effect=delayed), patch(
            "time.time", side_effect=lambda: now
        ):
            with self.assertRaisesRegex(PermissionError, "expired learning authority"):
                self.w.poll()
        self.assertEqual(self.p._state, "single")
        self.assertFalse(self.artifacts[self.b].exists())
        self.assertEqual(self.p.active_digest, self.a)
        self.assertEqual(self.p.release_generation, 1)
        self.p.close()
        self.assertEqual(self.open().active_digest, self.a)

    def test_planning_expiry_during_commit(self):
        self.planning_review(lambda rows: rows)
        deadline = time.time() + 30
        self.w._planning = replace(self.w._planning, expires=deadline)
        self._expire_at_commit(deadline)

    def test_repair_expiry_during_commit(self):
        self._expire_at_commit(self.r.expires)

    def test_replay_expiry_during_commit(self):
        self.d.forget(self.guard)
        guard = replace(self.r, ids=(3,4), replay_only=True, expires=time.time()+30)
        self.d.collect(guard)
        self._expire_at_commit(guard.expires)

    def test_reviewed_execution_persists_across_restart_and_retire(self):
        self.assertEqual(self.w.poll(), self.b)
        self.p.close()
        for config in ({"q8": False}, {"backend": "metal"}, {"kv_format": "int4"}):
            with self.assertRaisesRegex(PermissionError, "execution"):
                self.open(**config)
        pair = self.open()
        pair.retire(digest=self.a)
        pair.close()
        with self.assertRaisesRegex(PermissionError, "execution"):
            self.open(q8=False)
        self.assertEqual(self.open().active_digest, self.b)

    def successor_evidence(self, third, *, reproduce=True, omit_control=False):
        # Carry the previous held-out gain as retention and add a fresh challenge.
        h = self.assessment.encoded[0]
        roots = ((1,), (11,), (21,), (22,))
        panel = replace(
            self.assessment,
            bank=replace(self.assessment.bank, prompts=("one", "fresh", "three", "new")),
            targets=(("repair", 2, b"x"), ("repair", 7, b"d"),
                     ("retention", 6, b"z"), ("held_out", 9, b"w")),
            encoded=(h, *roots, *(h + x for x in roots)),
        )
        raw = panel.manifest
        report = json.loads(evidence(self.b, third, generation=3).report)
        report["inputs"] = digest(raw)
        for groups in report["results"].values():
            groups["repair"] = [[True, True], [False, True]]
        if not omit_control:
            # The independent base control must survive even after a gain moves to retention.
            panel = replace(panel, targets=(*panel.targets, ("retention", 4, b"y")),
                            bank=replace(panel.bank, prompts=(*panel.bank.prompts, "two")),
                            encoded=(h, *roots, (20,), *(h + x for x in roots), h + (20,)))
            raw = panel.manifest
            report["inputs"] = digest(raw)
            for groups in report["results"].values():
                groups["retention"] = [[reproduce, True], [True, True]]
        body = json.dumps(report).encode()
        return ReleaseEvidence(body, digest(body), raw)

    def test_prior_gain_missing_in_cached_parent_stops_successor_before_fit(self):
        self.assertEqual(self.w.poll(), self.b)
        self.p.close()
        pair = self.open()
        pair.retire(digest=self.a)
        d = Deployment(pair,"local",mode="auto")
        d.collect(replace(self.r,ids=(11,7)))
        d.collect(replace(self.r,replay_only=True))
        d.collect(replace(self.r,ids=(3,4),replay_only=True))
        h = self.assessment.encoded[0]
        roots = ((1,), (11,), (20,), (21,), (22,))
        self.assessment = replace(self.assessment,
            bank=replace(self.assessment.bank,prompts=("one","fresh","two","three","new")),
            targets=(("repair",2,b"x"),("repair",7,b"d"),("retention",4,b"y"),
                     ("retention",6,b"z"),("held_out",9,b"w")),
            encoded=(h,*roots,*(h+x for x in roots)))
        worker = CheckpointWorker(d,self.artifacts[self.b],self.root,python="unused",
            build=".",profile=self.profile,budget=1,batch_size=1,evaluate=self.evaluate,
            assessment=self.assessment,calibration=self.w._calibration)
        self.readiness.side_effect = _READINESS
        old = [(0,b"?"),(0,b"?"),(4,b"y"),(0,b"?"),(0,b"?")]
        cached = [(2,b"x"),*old[1:]]
        plain = [*cached[:3],(6,b"z"),old[4]]
        def capture(path, encoded, *args, **kwargs):
            if encoded == self.encoding:
                return self.baseline
            return dict(plain=plain,cached=cached) if path == worker.model else dict(plain=old,cached=old)
        self.capture.side_effect = capture
        worker._train = Mock(side_effect=AssertionError("unattainable fit started"))
        self.evaluate.reset_mock()
        self.measure.reset_mock()
        with self.assertRaises(AssessmentInfeasible):
            worker.poll()
        worker._train.assert_not_called()
        self.measure.assert_not_called()
        self.evaluate.assert_not_called()
        self.assertEqual(worker.last_readiness["blockers"],
                         [["first_token","parent","catalog","retention","prior_gain_missing"]])
        self.assertEqual(pair.active_digest,self.b)
        self.assertEqual(pair.release_generation,3)
        action, raw = pair._journal.db.execute(
            "SELECT action,counts FROM history ORDER BY id DESC LIMIT 1").fetchone()
        self.assertEqual(action,"assessment_infeasible")
        for key in pair._journal.prior_gains(self.b):
            self.assertNotIn(key,raw)

    def test_omitted_demonstration_rejected_after_restart(self):
        self.assertEqual(self.w.poll(), self.b)
        self.p.close()
        pair = self.open()
        pair.retire(digest=self.a)
        third = digest(b"third")
        path = self.root / "third"
        path.write_bytes(b"third")
        pair.stage(path, expected=third)
        # Preserve the held-out gain, replace the entire original repair panel.
        h = self.assessment.encoded[0]
        roots = ((11,), (20,), (21,), (22,))
        panel = replace(self.assessment,
            bank=replace(self.assessment.bank, prompts=("different", "two", "three", "new")),
            targets=(("repair",7,b"d"),("retention",4,b"y"),("retention",6,b"z"),("held_out",9,b"w")),
            encoded=(h,*roots,*(h+x for x in roots)))
        body = json.loads(evidence(self.b,third,generation=3).report)
        for groups in body["results"].values():
            groups["retention"] = [[True, True], [True, True]]
        body["inputs"] = digest(panel.manifest)
        report = json.dumps(body).encode()
        ev = ReleaseEvidence(report,digest(report),panel.manifest)
        with self.assertRaisesRegex(PermissionError,"evidence rejected"):
            pair.activate(parent=self.b,candidate=third,evidence=ev)
        self.assertEqual(pair.active_digest,self.b)

    def test_successor_cannot_drop_preserved_base_control(self):
        self.assertEqual(self.w.poll(), self.b)
        self.p.close()
        pair = self.open()
        pair.retire(digest=self.a)
        third = digest(b"third")
        self.artifacts[third] = self.root / "third"
        self.artifacts[third].write_bytes(b"third")
        pair.stage(self.artifacts[third], expected=third)
        with self.assertRaisesRegex(PermissionError, "evidence rejected"):
            pair.activate(parent=self.b, candidate=third,
                          evidence=self.successor_evidence(third, omit_control=True))
        self.assertEqual(pair.active_digest, self.b)
        pair.activate(parent=self.b, candidate=third, evidence=self.successor_evidence(third))
        self.assertEqual(pair.active_digest, third)

    def test_gains_follow_live_release(self):
        self.assertEqual(self.w.poll(), self.b)
        self.p.close()
        pair = self.open()
        pair.retire(digest=self.a)
        third = digest(b"third")
        self.artifacts[third] = self.root / "third"
        self.artifacts[third].write_bytes(b"third")
        pair.stage(self.artifacts[third], expected=third)
        prior = pair._journal.prior_gains(self.b)
        self.assertEqual(len(prior), 4)
        demos = pair._journal.prior_gains(self.b, demonstrations=True)
        self.assertEqual(len(demos), 2)
        self.assertTrue(set(demos).isdisjoint(prior))
        for ev in (evidence(self.b, third, generation=3),
                   self.successor_evidence(third, reproduce=False)):
            with self.assertRaisesRegex(PermissionError, "evidence rejected"):
                pair.activate(parent=self.b, candidate=third, evidence=ev)
            self.assertEqual(pair.active_digest, self.b)
        pair.activate(parent=self.b, candidate=third, evidence=self.successor_evidence(third))
        self.assertEqual(len(pair._journal.prior_gains(third)), 6)
        inherited = pair._journal.prior_gains(third, demonstrations=True)
        self.assertEqual(len(inherited), 4)
        self.assertLessEqual(set(demos), set(inherited))
        pair.close()
        restored = self.open()
        restored.rollback(candidate=third)
        restored.close()
        live = self.open()
        self.assertEqual(live.active_digest, self.b)
        self.assertEqual(live._journal.prior_gains(live.active_digest), prior)
        self.assertEqual(live._journal.prior_gains(live.active_digest, demonstrations=True), demos)

    def test_execution_check_also_covers_fallback(self):
        self.assertEqual(self.w.poll(), self.b)
        self.p.retire(digest=self.a)
        third = digest(b"third")
        self.artifacts[third] = self.root / "third"
        self.artifacts[third].write_bytes(b"third")
        self.p.stage(self.artifacts[third], expected=third)
        # Simulate an independent manual approval with no execution binding.
        self.p.activate(
            parent=self.b,
            candidate=third,
            evidence=self.successor_evidence(third),
        )
        self.p.close()
        with self.assertRaisesRegex(PermissionError, "execution"):
            self.open(q8=False)
        pair = self.open()
        pair.rollback(candidate=third)
        pair.close()
        with self.assertRaisesRegex(PermissionError, "execution"):
            self.open(q8=False)

    def test_legacy_manual_release_remains_unbound(self):
        self.artifacts[self.b].write_bytes(b"next")
        self.p.stage(self.artifacts[self.b], expected=self.b)
        self.p.activate(
            parent=self.a, candidate=self.b, evidence=evidence(self.a, self.b)
        )
        self.p.close()
        self.assertEqual(self.open(q8=False).active_digest, self.b)

    def test_recovery_refuses_replaced_directory(self):
        self.assertEqual(self.w.poll(), self.b)
        db = self.p._journal.db
        self.assertEqual(db.execute("SELECT * FROM training_scratch").fetchall(), [])
        path = self.root / (".slie-fit-" + "b" * 32)
        path.mkdir(mode=0o700)
        sentinel = path / "decisions.json"
        sentinel.write_text("unrelated")
        with db:
            db.execute(
                "INSERT INTO training_scratch VALUES (?,?)",
                (str(path.resolve()), "0:0"),
            )
        self.p.close()
        with self.assertRaisesRegex(PermissionError, "replaced"):
            self.open()
        self.assertEqual(sentinel.read_text(), "unrelated")
        self.assertEqual(self.artifacts[self.b].read_bytes(), b"next")

    def test_preexisting_candidate_restart_and_rollback(self):
        target = self.artifacts[self.b]
        target.write_bytes(b"next")
        inode = target.stat().st_ino
        self.assertEqual(self.p.active_digest, self.a)
        self.assertEqual(self.w.poll(), self.b)
        self.evaluate.assert_called_once()
        self.assertEqual(target.stat().st_ino, inode)
        self.p.close()
        recovered = self.open()
        self.assertEqual(recovered.active_digest, self.b)
        recovered.rollback(candidate=self.b)
        recovered.close()
        self.assertEqual(self.open().active_digest, self.a)
        self.assertEqual(self.base.read_bytes(), b"base")

    def test_preexisting_candidate_wrong_digest(self):
        target = self.artifacts[self.b]
        target.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.w.poll()
        self.assertEqual(target.read_bytes(), b"wrong")
        self.assertEqual(self.p.active_digest, self.a)
        self.assertEqual(self.p.release_generation, 1)

    def test_preexisting_candidate_requires_approval(self):
        target = self.artifacts[self.b]
        target.write_bytes(b"next")
        self.evaluate.return_value = replace(self.ev, approved_sha256=self.b)
        with self.assertRaises(PermissionError):
            self.w.poll()
        self.assertEqual(target.read_bytes(), b"next")
        self.assertEqual(self.p._state, "single")
        self.assertEqual(self.p.active_digest, self.a)
        self.p.close()
        self.assertEqual(self.open().active_digest, self.a)

    def test_preexisting_candidate_symlink_rejected(self):
        target = self.artifacts[self.b]
        other = self.root / "other"
        other.write_bytes(b"next")
        target.symlink_to(other)
        with self.assertRaises(FileExistsError):
            self.w.poll()
        self.assertTrue(target.is_symlink())
        self.assertEqual(self.p.active_digest, self.a)

    def test_public_batch_after_handoff(self):
        from slie_cpp.learning_runtime import _Observation
        from slie_cpp.public_batch import prepare
        from slie_cpp.semantic_intake import IntegerVerdict

        # Use the same token piece for the original approval and the fresh task.
        self.assessment = replace(self.assessment,
            targets=(("repair",2,b"2"),("retention",12,b"6"),self.assessment.targets[2]))
        raw = self.assessment.manifest
        report = json.loads(self.ev.report)
        report["inputs"] = digest(raw)
        body = json.dumps(report).encode()
        self.evaluate.return_value = ReleaseEvidence(body,digest(body),raw)
        self.measure.return_value["inputs"] = digest(raw)
        worker = CheckpointWorker(self.d,self.base,self.root,python="unused",build=".",
            profile=self.profile,budget=1,batch_size=1,evaluate=self.evaluate,
            assessment=self.assessment,calibration=self.w.calibration)
        worker._train = self.w._train
        self.assertEqual(worker.poll(), self.b)
        self.p.close()
        pair = self.open()
        pair.retire(digest=self.a)
        deployment = Deployment(pair, "local", mode="auto")
        parent = self.artifacts[self.b]
        tasks = (
            PublicTask("one", 2, self.r.expires, True, "local", (1, 1, 2, 8)),
            PublicTask("two", 2, self.r.expires, True, "local", (1, 3, 4, 8)),
        )
        pieces = {2: (False, b"2"), 4: (False, b"4"), 8: (False, b"\n")}
        self.patch("slie_cpp.sequence_targets.subprocess.check_output", return_value="1\n3\n")
        for module in ("public_batch", "sequence_targets"):
            self.patch("slie_cpp." + module + ".pieces", return_value=pieces)
        observed = {tasks[0]: b"2\n", tasks[1]: b"0\n"}
        authorize = Mock(side_effect=lambda task, digest: digest == self.a)
        reproduce = Mock(side_effect=lambda task, digest: observed[task])

        def prepare_again():
            return prepare(
                parent, self.root, tasks, scope="local", parent=self.b,
                original_model=self.base, authorize=authorize, reproduce=reproduce,
                check=lambda task, text: IntegerVerdict(task.canonical[2], int(text)),
            )

        with self.assertRaisesRegex(PermissionError, "unauthorized"):
            prepare_again()
        reproduce.assert_not_called()
        authorize.side_effect = lambda task, digest: digest == self.b
        batch = prepare_again()
        self.assertEqual(batch.outcomes, ("replay", "repair"))
        header = (7,) * 64
        roots = ((1,), (3,), (20,), (21,), (22,))
        encoded = (header, *roots, *(header + x for x in roots))
        self.encode.side_effect = lambda bank, *_: encoded if len(bank.prompts) == 5 else self.encoding
        panel = batch.freeze(
            parent, self.root, "public",
            retention=[("old", 12, b"6", b"6"), ("three", 6, b"z", b"z")],
            held_out=[("new", 10, b"0", b"0")],
        )
        self.assertEqual(panel.original, self.a)
        worker = CheckpointWorker(
            deployment, parent, self.root, python="unused", build=".",
            profile=self.profile, budget=1, batch_size=1, evaluate=self.evaluate,
            assessment=panel, calibration=self.w.calibration,
        )
        self.assertEqual(worker.parent, self.b)

        def score(model, seq, *args, **kwargs):
            self.assertEqual(model, parent)
            return [[(t, 0 if t == 4 else t, 0) for t in ids] for _, ids in seq]

        self.patch("slie_cpp.sequence_targets.scores", side_effect=score)

        def verify(task, output, digest):
            self.assertEqual(digest, self.b)
            return replace(self.r, ids=task.canonical[1:], replay_only=task == tasks[0])

        runtime = batch.runtime(worker, verify)
        worker._train = Mock(side_effect=RuntimeError("stop before fit"))
        for i, status in ((1, "collected"), (0, "protected")):
            obs = _Observation(tasks[i], runtime._stamp(tasks[i]))
            obs.append(observed[tasks[i]])
            self.assertEqual(runtime._verify(obs), status)
            if i == 1:
                self.assertEqual(runtime._poll(), "idle")
                worker._train.assert_not_called()

        # Candidate preserves all original successes but drops a parent-only
        # independent answer. The ordinary assessment must still veto it.
        candidate = self.root / "third"
        candidate.write_bytes(b"third")

        def capture(path, *args):
            success = {
                self.base: (False, False, True, False, False),
                parent: (True, False, True, True, False),
                candidate: (True, True, True, False, True),
            }[path]
            responses = [
                ((token,), (piece,), "stop", piece, True) if ok
                else ((99,), (b"?",), "stop", b"?", True)
                for (_, token, piece), ok in zip(panel.targets, success, strict=True)
            ]
            return {"plain": responses, "cached": responses}

        self.patch("slie_cpp.evaluation.checkpoint.capture", side_effect=capture)
        self.readiness.side_effect = _READINESS
        with self.assertRaisesRegex(RuntimeError, "stop before fit"):
            runtime._poll()
        rows = worker._train.call_args.args[1]
        self.assertEqual([r["target"] for r in rows], [4, 8, 2, 8])
        self.assertEqual([r.get("guard") for r in rows], [None] + ["confidence"] * 3)
        measured = _MEASURE(panel, self.root, (parent, self.b), (candidate, digest(b"third")))
        self.assertFalse(measured["passed"])
        for mode in ("plain", "catalog"):
            for role, prior in (("original", False), ("parent", True)):
                self.assertEqual(measured["comparisons"][role][mode]["retention"][1],
                                 [prior, False])
        self.assertEqual(pair.active_digest, self.b)

    def test_handoff_restart_rollback(self):
        self.assertEqual(self.w.poll(), self.b)
        self.assertFalse(self.w.current())
        self.assertFalse(self.d._pending)
        self.p.close()
        p = self.open()
        self.assertEqual(p.active_digest, self.b)
        p.rollback(candidate=self.b)
        p.close()
        self.assertEqual(self.open().active_digest, self.a)

    def emit_guard_veto(self, callback=None):
        # Real worker provenance, cleanup and journal. Only the fit process is fake.
        del self.w._train

        def emit(args, **kwargs):
            out = Path(args[5])
            out.mkdir()
            meta = json.loads(Path(args[4]).read_bytes())
            meta.update(profile_sha256=self.w.profile_hash, budget=self.w.budget)
            (out / "training.json").write_text(json.dumps(meta))
            (out / "candidate.gguf").write_bytes(b"next")
            (out / "candidate.sha256").write_text(self.b)
            vote = {
                "count": 1,
                "lost": [0],
                "passed": False,
                "mean_nll_increase": 0.5,
                "worst_increase": 0.5,
                "extra": "private sentinel",
            }
            (out / "guard_audit.json").write_text(json.dumps({"confidence": vote}))
            group = {
                "count": 1,
                "wrong_in_both": 0,
                "different_wrong_winners": 0,
                "wrong_only_after_edit": 1,
                "restored_after_edit": 0,
                "conversion_mean_nll_delta": 0.0,
                "edit_mean_nll_delta": 0.5,
            }
            evidence = {
                "parent": self.a,
                "candidate": self.b,
                "control": "a" * 64,
                "groups": {"confidence": group},
            }
            (out / "conversion.json").write_text(json.dumps(evidence))
            if callback:
                callback()
            raise subprocess.CalledProcessError(1, args)

        return self.patch("slie_cpp.checkpoint_worker.subprocess.run", side_effect=emit)

    def test_worker_binds_native_alignment(self):
        policy = dict(python="unused", build=".", profile=self.profile, budget=1,
                      batch_size=1, evaluate=self.evaluate, assessment=self.assessment,
                      calibration=self.w.calibration)
        for options in (dict(align_native=1), dict(align_native=True, edit_radius=1)):
            with self.assertRaisesRegex(ValueError, "worker policy"):
                CheckpointWorker(self.d, self.base, self.root, **policy, **options)
        self.w = CheckpointWorker(self.d, self.base, self.root, **policy, align_native=True)
        self.w._train = Mock()
        fit = self.emit_guard_veto()
        with self.assertRaisesRegex(PermissionError, "provenance mismatch"):
            self.w.poll()
        self.assertIn("--align-native", fit.call_args.args[0])
        self.evaluate.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)

    def test_worker_binds_cpu_fitting(self):
        policy = dict(python="unused", build=".", profile=self.profile, budget=1,
                      batch_size=1, evaluate=self.evaluate, assessment=self.assessment,
                      calibration=self.w.calibration)
        with self.assertRaisesRegex(ValueError, "worker policy"):
            CheckpointWorker(self.d, self.base, self.root, **policy, cpu_fit=1)
        self.w = CheckpointWorker(self.d, self.base, self.root, **policy, cpu_fit=True)
        self.w._train = Mock()
        fit = self.emit_guard_veto()
        with self.assertRaisesRegex(PermissionError, "provenance mismatch"):
            self.w.poll()
        self.assertIn("--cpu-fit", fit.call_args.args[0])
        self.evaluate.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)

    def test_worker_binds_confidence_restoration(self):
        policy = dict(python="unused", build=".", profile=self.profile, budget=1,
                      batch_size=1, evaluate=self.evaluate, assessment=self.assessment,
                      calibration=self.w.calibration)
        for options in (dict(restore_confidence=1), dict(restore_confidence=True, edit_radius=1)):
            with self.assertRaisesRegex(ValueError, "worker policy"):
                CheckpointWorker(self.d, self.base, self.root, **policy, **options)
        self.w = CheckpointWorker(self.d, self.base, self.root, **policy, restore_confidence=True)
        self.w._train = Mock()
        fit = self.emit_guard_veto()
        with self.assertRaisesRegex(PermissionError, "provenance mismatch"):
            self.w.poll()
        self.assertIn("--restore-confidence", fit.call_args.args[0])
        self.evaluate.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)

    def test_worker_binds_factor_budget(self):
        policy = dict(python="unused", build=".", profile=self.profile, budget=1,
                      batch_size=1, evaluate=self.evaluate, assessment=self.assessment,
                      calibration=self.w.calibration)
        for bad in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "worker policy"):
                CheckpointWorker(self.d, self.base, self.root, **policy, factor_bytes=bad)
        self.w = CheckpointWorker(self.d, self.base, self.root, **policy, factor_bytes=4096)
        self.w._train = Mock()
        fit = self.emit_guard_veto()
        # Simulate an older trainer that ignored the requested ranking policy.
        with self.assertRaisesRegex(PermissionError, "provenance mismatch"):
            self.w.poll()
        args = fit.call_args.args[0]
        self.assertEqual(args[args.index("--factor-bytes") + 1], "4096")
        self.evaluate.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)

    def test_no_improvement_is_a_terminal_planning_rejection(self):
        from slie_cpp.training_scratch import NO_IMPROVEMENT
        del self.w._train

        def reject(args, **kwargs):
            out = Path(args[5])
            out.mkdir()
            (out / "fit_rejected.json").write_text('{"history":"private sentinel"}')
            raise subprocess.CalledProcessError(NO_IMPROVEMENT, args)

        with patch("slie_cpp.checkpoint_worker.subprocess.run", side_effect=reject) as fit:
            with self.assertRaisesRegex(PlanningRejected, "no improving"):
                self.w.poll()
            self.assertIsNone(self.w.poll())
            fit.assert_called_once()
        self.audit.assert_not_called()
        self.evaluate.assert_not_called()
        self.assertFalse(list(self.root.rglob("*.json")))
        self.p.close()
        recovered = self.open()
        self.assertEqual(recovered.active_digest, self.a)
        event, = recovered._journal.db.execute(
            "SELECT action, reviewed, inputs, counts FROM history WHERE action!='initial'"
        ).fetchall()
        self.assertEqual(event[:3], ("reject_step", None, self.w.profile_hash))
        self.assertEqual(json.loads(event[3]), {"repairs": 1, "protected": 1})
        self.assertNotIn(b"private sentinel", (self.root / "journal").read_bytes())

    def test_rejection_reports_only_aggregate_step_reasons(self):
        from slie_cpp.training_scratch import NO_IMPROVEMENT
        del self.w._train

        def reject(args, **kwargs):
            out = Path(args[5])
            out.mkdir()
            history = [dict(step=0,loss=3,eligible=True),
                       dict(step=1,loss=2,eligible=False,margins=[1.,1.],
                            protection={"sensitive label":dict(passed=False,lost=1)})]
            (out / "fit_rejected.json").write_text(json.dumps(dict(history=history)))
            raise subprocess.CalledProcessError(NO_IMPROVEMENT, args)

        with patch("slie_cpp.checkpoint_worker.subprocess.run", side_effect=reject):
            with self.assertRaises(PlanningRejected):
                self.w.poll()
        self.assertEqual(self.w.last_step_rejection, dict(proposed=1,improved_loss=1,
                                                        first_failure={"guard_winner":1},
                                                        repair_positions=1,best_positive_margins=1,
                                                        all_repairs_positive_steps=1))
        self.assertFalse(list(self.root.rglob("*.json")))
        self.assertNotIn(b"sensitive label", (self.root / "journal").read_bytes())
        self.evaluate.assert_not_called()

    def test_missing_fit_marker_keeps_subprocess_failure(self):
        from slie_cpp.training_scratch import NO_IMPROVEMENT
        del self.w._train
        error = subprocess.CalledProcessError(NO_IMPROVEMENT, [])
        with patch("slie_cpp.checkpoint_worker.subprocess.run", side_effect=error):
            with self.assertRaises(subprocess.CalledProcessError):
                self.w.poll()
        self.assertEqual(self.p.active_digest, self.a)

    def test_fit_guard_veto_recovers_once_without_candidate_or_inputs(self):
        fit = self.emit_guard_veto()
        with self.assertRaisesRegex(EvidenceRejected, "native guard regression"):
            self.w.poll()
        self.assertIsNone(self.w.poll())
        fit.assert_called_once()
        self.audit.assert_not_called()
        self.evaluate.assert_not_called()
        self.assertFalse(list(self.root.rglob("*.gguf")))
        self.assertFalse(list(self.root.rglob("*.json")))
        self.p.close()
        with self.assertRaises(PermissionError):
            open_release(self.root / "journal", scope="other", artifacts=self.artifacts)
        recovered = self.open()
        self.assertEqual(
            (recovered.active_digest, recovered.release_generation), (self.a, 1)
        )
        (event,) = recovered._journal.db.execute(
            "SELECT action, reviewed, inputs, counts FROM history WHERE action!='initial'"
        ).fetchall()
        self.assertEqual(event[:3], ("reject_guard", self.b, self.w.profile_hash))
        self.assertEqual(
            json.loads(event[3]),
            {
                "stage": "fit",
                "groups": {"confidence": {"count": 1, "losses": 1, "passed": False}},
            },
        )
        self.assertNotIn(b"private sentinel", (self.root / "journal").read_bytes())

    def test_fit_guard_revocation_excludes_result(self):
        self.emit_guard_veto(lambda: self.d.forget(self.guard))
        with self.assertRaisesRegex(PermissionError, "expired"):
            self.w.poll()
        self.assertEqual(
            self.p._journal.db.execute("SELECT count(*) FROM history").fetchone(), (1,)
        )
        self.assertFalse(list(self.root.rglob("*.gguf")))

    def test_fit_guard_stale_profile_excludes_result(self):
        self.emit_guard_veto(lambda: self.profile.write_bytes(b"replacement"))
        with self.assertRaisesRegex(PermissionError, "source changed"):
            self.w.poll()
        self.assertEqual(
            self.p._journal.db.execute("SELECT count(*) FROM history").fetchone(), (1,)
        )
        self.assertFalse(list(self.root.rglob("*.gguf")))

    def test_replay_guard_confidence_only_loss_is_recorded(self):
        self.audit.return_value = {
            "confidence": {
                "count": 1,
                "lost": [],
                "passed": False,
                "mean_nll_increase": 0.1,
            }
        }
        with self.assertRaises(EvidenceRejected):
            self.w.poll()
        (raw,) = self.p._journal.db.execute(
            "SELECT counts FROM history WHERE action='reject_guard'"
        ).fetchone()
        self.assertEqual(
            json.loads(raw),
            {
                "stage": "replay",
                "groups": {"confidence": {"count": 1, "losses": 0, "passed": False}},
            },
        )
        self.assertIsNone(self.w.poll())

    def test_guard_veto_invalid_report_cannot_write_event(self):
        self.audit.return_value = {
            "confidence": {
                "count": 1,
                "lost": [0, 0],
                "passed": False,
                "mean_nll_increase": 0.1,
            }
        }
        with self.assertRaisesRegex(EvidenceRejected, "inconsistent counts"):
            self.w.poll()
        self.assertEqual(
            self.p._journal.db.execute("SELECT count(*) FROM history").fetchone(), (1,)
        )

    def test_guard_journal_failure_preserves_parent_and_cleans_scratch(self):
        fit = self.emit_guard_veto()
        with (
            patch.object(self.p._journal, "_append", side_effect=OSError("disk full")),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            self.w.poll()
        self.assertIsNone(self.w.poll())
        fit.assert_called_once()
        self.assertFalse(self.d._training)
        self.assertFalse(list(self.root.rglob("*.gguf")))
        self.assertFalse(list(self.root.rglob("*.json")))
        self.p.close()
        self.assertEqual(self.open().active_digest, self.a)

    def test_rejected_guard_does_not_retrain(self):
        self.audit.return_value = {"confidence": {"passed": False}}
        with self.assertRaises(EvidenceRejected):
            self.w.poll()
        self.evaluate.assert_not_called()
        self.assertIsNone(self.w.poll())
        self.w._train.assert_called_once()
        self.assertFalse(self.artifacts[self.b].exists())

    def test_revoke_during_evaluation(self):
        def revoke(*_):
            self.d.forget(self.guard)
            return self.ev

        self.evaluate.side_effect = revoke
        with self.assertRaises(PermissionError):
            self.w.poll()
        self.assertEqual(self.p.stats()["checkpoint_state"], "single")
        self.assertEqual(self.p.active_digest, self.a)
        self.assertFalse(self.artifacts[self.b].exists())

    def test_conversion_only_veto_precedes_approval(self):
        self.credit.return_value = {"sufficient": False}
        with self.assertRaisesRegex(AssessmentRejected,"beyond conversion"):
            self.w.poll()
        self.evaluate.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)
        self.assertEqual(self.w.last_attribution, {"sufficient": False})
        self.assertFalse(self.artifacts[self.b].exists())

    def test_new_gain_cannot_hide_inherited_loss_before_approval(self):
        # The editor traded one previous success for one new answer, while
        # reporting success against the original and a stale aggregate pass.
        pairs = self.measure.return_value["comparisons"]
        pairs["parent"] = json.loads(json.dumps(pairs["original"]))
        pairs["original"]["plain"]["held_out"] = [[False, False], [False, True]]
        pairs["parent"]["plain"]["held_out"] = [[True, False], [False, True]]
        with self.assertRaises(AssessmentRejected):
            self.w.poll()
        self.credit.assert_not_called()
        self.evaluate.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)
        self.assertFalse(self.artifacts[self.b].exists())
        action, summary = self.p._journal.db.execute(
            "SELECT action,counts FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertEqual(action, "reject_assessment")
        self.assertEqual(json.loads(summary)["inherited_losses"],
                         {"comparisons": {"plain": {"held_out": 1}}})

    def test_assessment_veto_precedes_approval(self):
        self.measure.return_value["passed"] = False
        self.measure.return_value["comparisons"]["original"]["plain"]["retention"] = [
            [True, False]
        ]
        with self.assertRaises(AssessmentRejected):
            self.w.poll()
        self.evaluate.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)
        self.assertFalse(self.artifacts[self.b].exists())
        action, inputs, reviewed, summary = self.p._journal.db.execute(
            "SELECT action,inputs,reviewed,counts FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertEqual(
            (action, inputs, reviewed),
            ("reject_assessment", digest(self.ev.inputs), self.b),
        )
        self.assertEqual(
            json.loads(summary)["original"]["plain"]["retention"]["losses"], 1
        )

    def test_approval_must_match_measurements(self):
        body = json.loads(self.ev.report)
        body["results"]["plain"]["held_out"] = [[True, True], [False, True]]
        raw = json.dumps(body).encode()
        self.evaluate.return_value = ReleaseEvidence(raw, digest(raw), self.ev.inputs)
        with self.assertRaisesRegex(EvidenceRejected, "disagrees"):
            self.w.poll()
        self.assertFalse(self.artifacts[self.b].exists())

    def test_disputed_repair_target_rejected_before_fit(self):
        self.w._assessment = replace(
            self.assessment,
            targets=(("repair", 13, b"x"), *self.assessment.targets[1:]),
        )
        self.w.manifest = self.w._assessment.manifest
        with self.assertRaisesRegex(PermissionError, "target"):
            self.w.poll()
        self.w._train.assert_not_called()

    def test_mutated_protocol_rejected_before_fit(self):
        self.w.manifest = json.dumps({"plain": {}, "catalog": {}}).encode()
        with self.assertRaisesRegex(PermissionError, "assessment"):
            self.w.poll()
        self.w._train.assert_not_called()

    def test_wrong_manifest(self):
        self.evaluate.return_value = replace(self.ev, inputs=b"not pinned")
        with self.assertRaises(EvidenceRejected):
            self.w.poll()
        self.assertEqual(self.p.active_digest, self.a)

    def test_rejected_journal_evidence(self):
        self.evaluate.return_value = replace(self.ev, approved_sha256=self.b)
        with self.assertRaises(PermissionError):
            self.w.poll()
        self.assertEqual(self.p.stats()["checkpoint_state"], "single")
        self.assertFalse(self.artifacts[self.b].exists())

    def test_no_unapproved_training(self):
        self.d.configure("auto", paused=True)
        self.assertIsNone(self.w.poll())
        self.d.configure("auto")
        self.profile.write_bytes(b"changed")
        with self.assertRaises(PermissionError):
            self.w.poll()
        self.w._train.assert_not_called()
        self.assertFalse(self.d._training)

    def test_overlap_and_omitted_repairs(self):
        rows = [{"x": [1], "repair": True}, {"x": [3], "repair": False}]
        for name in ("repair", "held_out", "retention"):
            groups = json.loads(self.ev.inputs)
            groups["plain"][name] = [prefix_id([3])]
            with self.assertRaises(PermissionError):
                check_manifest(json.dumps(groups).encode(), rows)

    def test_native_veto_after_successful_training_guards(self):
        self.capture.side_effect = [
            self.baseline,
            {**self.baseline, "plain": [(9, b"changed")]},
        ]
        with self.assertRaisesRegex(CalibrationRejected, "native calibration"):
            self.w.poll()
        self.audit.assert_called_once()
        self.evaluate.assert_not_called()
        report = self.w.last_calibration
        self.assertFalse(report["passed"])
        self.assertEqual(report["changed"]["parent"], {"plain": 1, "cached": 0})
        self.assertEqual(report["changed"]["original"]["plain"], 1)
        self.assertNotIn("word", json.dumps(report))
        action, reviewed, counts, bank = self.p._journal.db.execute(
            "SELECT action, reviewed, counts, inputs FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertEqual((action, reviewed), ("reject_calibration", self.b))
        self.assertEqual(json.loads(counts), report)
        self.assertEqual(bank, prefix_id(self.encoding))
        self.assertEqual(self.p.active_digest, self.a)
        self.assertEqual(self.p.release_generation, 1)
        self.assertFalse(self.artifacts[self.b].exists())
        self.assertIsNone(self.w.poll())
        self.w._train.assert_called_once()

    def continuation_worker(self):
        return CheckpointWorker(
            self.d,
            self.base,
            self.root,
            python="unused",
            build=".",
            profile=self.profile,
            budget=1,
            batch_size=1,
            evaluate=self.evaluate,
            assessment=self.assessment,
            calibration=replace(
                self.w.calibration, continuation=Continuation(3, "line")
            ),
        )

    def test_single_token_guard_inside_calibration_continuation(self):
        worker = self.continuation_worker()
        self.d.forget(self.guard)
        self.d.collect(replace(self.r, first=2, ids=(5, 7, 9), replay_only=True))
        with self.assertRaisesRegex(PermissionError, "independent sequence overlap"):
            worker.poll()
        self.capture.assert_not_called()

    def test_unchanged_continuation_still_needs_approval(self):
        worker = self.continuation_worker()
        worker._train = self.w._train
        answer = _Response((1, 2), (b"a", b"\n"), None, True)
        self.capture.return_value = {k: [answer] for k in self.baseline}
        self.evaluate.return_value = None
        with self.assertRaisesRegex(EvidenceRejected, "missing independent"):
            worker.poll()
        self.assertTrue(worker.last_calibration["passed"])
        self.assertEqual(self.p.active_digest, self.a)
        self.measure.assert_called_once()
        self.evaluate.assert_called_once()

    def test_cutoff_prevents_fit_even_when_identical(self):
        worker = self.continuation_worker()
        stream = _Response((1, 2, 3), (b"a", b"b", b"c"), "length", False)
        self.capture.return_value = {k: [stream] for k in self.baseline}
        worker._train = Mock()
        with self.assertRaises(ReferenceConflict):
            worker.poll()
        worker._train.assert_not_called()
        self.assertTrue(worker.last_preflight["identical"])
        self.assertEqual(worker.last_preflight["cutoffs"]["parent"]["cached"], 1)
        self.assertIsNone(worker.veto_cases)

    def test_later_bytes_veto_before_assessment(self):
        worker = self.continuation_worker()
        worker._train = self.w._train
        answer = _Response((1, 2), (b"a", b"\n"), None, True)
        original = {k: [answer] for k in self.baseline}
        self.capture.side_effect = [
            original,
            {**original, "cached": [replace(answer, pieces=(b"a", b".\n"))]},
        ]
        with self.assertRaises(CalibrationRejected):
            worker.poll()
        self.assertEqual(self.capture.call_count, 2)
        self.assertEqual(self.capture.call_args.kwargs["modes"], ("plain", "cached"))
        self.assertIsNone(worker.last_calibration["cache_mismatches"])
        drift = worker.veto_cases["cases"]["parent"]["drift"]["cached"]
        self.assertEqual(drift["suffix"]["indices"], (0,))
        self.assertEqual(drift["initial"]["count"], 0)
        bank, raw = self.p._journal.db.execute(
            "SELECT inputs,counts FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertEqual(bank, worker.calibration.input_id(self.encoding))
        self.assertNotEqual(bank, prefix_id(self.encoding))
        self.assertNotIn("indices", raw)
        self.assertEqual(self.p.active_digest, self.a)
        self.measure.assert_not_called()
        self.evaluate.assert_not_called()
        self.d.forget(self.guard)
        self.assertIsNone(worker.veto_cases)

    def test_stop_only_and_cache_parity(self):
        bank = self.continuation_worker().calibration
        answer = _Response((1, 2), (b"a", b""), "stop", True)
        original = {k: [answer] for k in self.baseline}
        changed = {
            **original,
            "header": [replace(answer, finish="length", stopped=False)],
        }
        self.capture.side_effect = [original, changed]
        summary, cases = bank.replay_detailed(
            self.root,
            self.encoding,
            self.a,
            (self.base, self.a),
            (self.profile, digest(b"profile")),
            stop_on_veto=False,
        )
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["cache_mismatches"]["candidate"], 1)
        drift = cases["parent"]["drift"]["header"]
        self.assertEqual(
            [drift[k]["count"] for k in ("initial", "suffix", "stop")], [0, 0, 1]
        )

    def test_policy_replacement_during_measurement(self):
        worker = self.continuation_worker()
        with self.assertRaises(AttributeError):
            worker.calibration = self.w.calibration

        def swap(*args, **kwargs):
            worker._calibration = self.w.calibration
            answer = _Response((1, 2), (b"a", b"\n"), None, True)
            return {k: [answer] for k in self.baseline}

        self.capture.side_effect = swap
        with self.assertRaisesRegex(PermissionError, "calibration authority"):
            worker.poll()
        self.assertIsNone(worker.last_preflight)

    def test_replay_screened_again_before_scratch(self):
        engine = self.p._live.engine
        engine.repair_bytes = lambda ids: b"api_key=fixture-only" if ids == (4,) else b"safe"
        scratch = self.patch("slie_cpp.checkpoint_worker.training_directory")
        with self.assertRaisesRegex(PermissionError, "^public lesson excluded$"):
            self.w.poll()
        scratch.assert_not_called()
        self.assertFalse(self.d._training)

    def test_checkpoint_excluded_answer(self):
        task = PublicTask("approved", 1, self.r.expires, True, "local", (1, 11, 12))
        self.patch("slie_cpp.sequence_targets.subprocess.check_output", return_value="11\n")
        verify = Mock()
        engine = self.p._live.engine
        engine.answer_bytes = Mock(return_value=b"api_key=fixture-only")
        before = dict(self.d._records)
        with self.assertRaisesRegex(PermissionError, "^public lesson excluded$"):
            LearningRuntime(self.w, [task], verify)
        engine.answer_bytes.assert_called_once_with((12,))
        self.assertEqual(before, self.d._records)
        verify.assert_not_called()

    def test_checkpoint_prompt_registration(self):
        task = PublicTask("approved", 1, self.r.expires, True, "local", (1, 11, 12))
        run = self.patch("slie_cpp.sequence_targets.subprocess.check_output")
        verify = Mock()
        for invalid in (replace(task, scope="other"), replace(task, expires=0)):
            with self.assertRaises(ValueError):
                LearningRuntime(self.w, [invalid], verify)
        run.assert_not_called()
        run.return_value = "12\n"
        with self.assertRaisesRegex(PermissionError, "unbound"):
            LearningRuntime(self.w, [task], verify)

        def withdraw(*args, **kwargs):
            self.d.forget(self.guard)
            return "11\n"

        run.side_effect = withdraw
        with self.assertRaisesRegex(PermissionError, "stale"):
            LearningRuntime(self.w, [task], verify)
        verify.assert_not_called()

    def test_checkpoint_changed_during_registration(self):
        task = PublicTask("approved", 1, self.r.expires, True, "local", (1, 11, 12))

        def mutate(*args, **kwargs):
            self.base.write_bytes(b"changed")
            return "11\n"

        run = self.patch(
            "slie_cpp.sequence_targets.subprocess.check_output", side_effect=mutate
        )
        with self.assertRaisesRegex(PermissionError, "changed during"):
            LearningRuntime(self.w, [task], Mock())
        with self.assertRaises(PermissionError):
            LearningRuntime(self.w, [task], Mock())
        run.assert_called_once()

    def test_local_veto_positions_are_revocable_and_private(self):
        self.patch(
            "slie_cpp.sequence_targets.subprocess.check_output", return_value="1\n"
        )
        runtime = LearningRuntime(
            self.w,
            [PublicTask("sample", 1, self.r.expires, True, "local", (1, 1, 2))],
            Mock(),
        )
        self.capture.side_effect = [
            self.baseline,
            {**self.baseline, "plain": [(8, b"new")], "cached": [(9, b"word")]},
        ]
        with self.assertRaises(CalibrationRejected):
            self.w.poll()
        detail = self.w.veto_cases
        self.assertEqual(detail["inputs"], prefix_id(self.encoding))
        self.assertEqual(detail["candidate"], self.b)
        for role in ("original", "parent"):
            cases = detail["cases"][role]
            self.assertEqual(cases["both"], {"count": 1, "indices": (0,)})
            self.assertIsNone(cases["header"])
        self.assertIsNone(detail["cases"]["cache_mismatches"])
        detail["cases"].clear()
        self.assertIn("parent", self.w.veto_cases["cases"])
        report = self.p._journal.db.execute(
            "SELECT counts FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
        for text in (report, json.dumps(runtime.snapshot())):
            for private in ("indices", "both", "sample", "word", "new"):
                self.assertNotIn(private, text)
        self.d.forget(self.guard)
        self.assertIsNone(self.w.veto_cases)

    def test_expired_veto_authority(self):
        self.capture.side_effect = [
            self.baseline,
            {**self.baseline, "cached": [(9, b"x")]},
        ]
        with self.assertRaises(CalibrationRejected):
            self.w.poll()
        with patch("time.time", return_value=self.r.expires + 1):
            self.assertIsNone(self.w.veto_cases)

    def test_veto_attribution_cap_and_distinct_contexts(self):
        bank = replace(self.w.calibration, prompts=tuple(str(i) for i in range(100)))
        stable = (1, b"a")
        changed = (1, b"b")
        baseline = {mode: [stable] * 100 for mode in ("plain", "cached", "header")}
        candidate = {
            "plain": [changed] * 92 + [stable] * 8,
            "cached": [stable] * 8 + [changed] * 92,
            "header": [stable] * 9 + [changed] * 91,
        }
        self.capture.side_effect = [baseline, candidate]
        report, detail = bank.replay_detailed(
            self.root,
            self.encoding,
            self.a,
            (self.base, self.a),
            (self.profile, digest(b"profile")),
        )
        self.assertFalse(report["passed"])
        groups = detail["parent"]
        self.assertEqual(groups["both"], {"count": 84, "indices": tuple(range(8, 72))})
        self.assertEqual(groups["plain_only"]["indices"], tuple(range(8)))
        self.assertEqual(groups["cached_only"]["indices"], tuple(range(92, 100)))
        self.assertEqual(groups["header"]["count"], 91)
        self.assertEqual(detail["cache_mismatches"]["candidate"]["indices"], (8,))
        self.assertEqual(report["cache_mismatches"]["candidate"], 1)

    def test_cached_bytes_diverge(self):
        self.capture.side_effect = [
            self.baseline,
            {**self.baseline, "cached": [(8, b"drift")]},
        ]
        with self.assertRaises(CalibrationRejected):
            self.w.poll()
        self.assertEqual(self.w.last_calibration["changed"]["parent"]["cached"], 1)
        self.assertIsNone(self.w.last_calibration["cache_mismatches"])
        self.evaluate.assert_not_called()

    def test_original_and_parent_checked_independently(self):
        parent = self.root / "parent"
        parent.write_bytes(b"parent")
        changed = {**self.baseline, "plain": [(7, b"another")]}
        self.capture.side_effect = [self.baseline, changed, changed]
        report = self.w.calibration.replay(
            self.root,
            self.encoding,
            self.a,
            (parent, digest(b"parent")),
            (self.profile, digest(b"profile")),
        )
        self.assertEqual(report["changed"]["original"]["plain"], 1)
        self.assertEqual(report["changed"]["parent"]["plain"], 0)
        self.assertFalse(report["passed"])

    def test_changed_candidate_tokenization(self):
        self.encode.side_effect = [self.encoding, ()]
        with self.assertRaisesRegex(PermissionError, "tokenizer"):
            self.w.poll()
        self.evaluate.assert_not_called()

    def test_no_calibration_overlap(self):
        for tokens in ([1], [3], [5], [7] * 64 + [5]):
            rows = [{"x": [1], "repair": True}, {"x": [3], "repair": False}]
            manifest = json.loads(self.ev.inputs)
            manifest["catalog"]["held_out"] = [prefix_id([5])]
            manifest["plain"]["retention"] = [prefix_id([7] * 64 + [5])]
            with self.assertRaises(PermissionError):
                check_manifest(json.dumps(manifest).encode(), rows, [tokens])

    def test_revocation_during_calibration(self):
        def capture(path, encoded, authorize, *, modes):
            if path != self.base:
                self.d.forget(self.guard)
            return self.baseline

        self.capture.side_effect = capture
        with self.assertRaises(PermissionError):
            self.w.poll()
        self.evaluate.assert_not_called()
        self.assertIsNone(self.w.last_calibration)
        self.assertIsNone(self.w.veto_cases)

    def restart_worker(self):
        self.p.close()
        for stub in reversed(self.worker_patches):
            stub.stop()
        self.start_worker(self.root, recover=True)

    def test_reopened_rejection_skips_fit_even_with_fresh_consent(self):
        self.measure.return_value["passed"] = False
        with self.assertRaises(AssessmentRejected):
            self.w.poll()
        self.restart_worker()
        with self.assertRaises(PreviouslyRejected):
            self.w.poll()
        self.w._train.assert_not_called()
        self.readiness.assert_not_called()
        self.evaluate.assert_not_called()
        self.assertFalse(self.d._pending)
        self.assertEqual(self.p._journal.db.execute(
            "SELECT action FROM history ORDER BY id").fetchall(),
            [("initial",), ("reject_assessment",)])
        self.assertEqual(self.p.active_digest, self.a)

    def test_changed_plan_can_activate_and_clear_old_generation_markers(self):
        self.measure.return_value["passed"] = False
        with self.assertRaises(AssessmentRejected):
            self.w.poll()
        self.restart_worker()
        self.w.budget += 1
        self.assertEqual(self.w.poll(), self.b)
        self.assertEqual(self.p._journal.db.execute(
            "SELECT count(*) FROM rejected_batches").fetchone()[0], 0)
        self.p.rollback(candidate=self.b)
        self.assertEqual(self.p.active_digest, self.a)
        self.assertEqual(self.p.release_generation, 3)

    def test_rejection_identity_binds_guard_evidence_not_arrival_order(self):
        repair, guard = self.d._records[self.key], self.d._records[self.guard]
        identity = self.w._batch_fingerprint
        key = identity([repair, guard])
        self.assertEqual(key, identity([replace(guard, expires=guard.expires+1), repair]))
        self.assertNotEqual(key, identity([repair, replace(guard, ids=(3, 5))]))
        self.assertNotEqual(key, identity([replace(repair, replay_only=True), guard]))

    def test_journal_veto_and_marker_commit_together(self):
        db = self.p._journal.db
        db.execute("CREATE TRIGGER stop_marker BEFORE INSERT ON rejected_batches "
                   "BEGIN SELECT RAISE(ABORT, 'marker failure'); END")
        self.measure.return_value["passed"] = False
        with self.assertRaisesRegex(sqlite3.IntegrityError, "marker failure"):
            self.w.poll()
        self.assertEqual(db.execute("SELECT action FROM history").fetchall(), [("initial",)])
        self.assertEqual(db.execute("SELECT * FROM rejected_batches").fetchall(), [])

    def test_legacy_journal_reopens_without_inventing_batch_identity(self):
        self.p._journal.db.execute("DROP TABLE rejected_batches")
        self.restart_worker()
        self.assertEqual(self.w.poll(), self.b)

    def test_restart_after_native_rejection(self):
        self.capture.side_effect = [
            self.baseline,
            self.baseline,
            self.baseline,
            {**self.baseline, "header": [(7, b"change")]},
        ]
        with self.assertRaises(CalibrationRejected):
            self.w.poll()
        self.p.close()
        restored = self.open()
        self.assertEqual(restored.active_digest, self.a)
        self.assertEqual(restored.release_generation, 1)
        self.assertEqual(restored._journal.initial, self.a)

    def test_mutual_cache_mismatch_still_rejected(self):
        changed = {**self.baseline, "header": [(9, b"header")]}
        self.capture.side_effect = [self.baseline, self.baseline, changed, changed]
        with self.assertRaises(CalibrationRejected):
            self.w.poll()
        self.assertEqual(self.w.last_calibration["cache_mismatches"]["parent"], 1)
        self.evaluate.assert_not_called()

    def test_missing_results_cannot_pass(self):
        self.capture.return_value = {**self.baseline, "cached": []}
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.w.poll()
        self.evaluate.assert_not_called()

    def bank(self):
        state = initial(self.a)
        for x in ((11,), (12,), (13,), (14,)):
            state = advance(state, x)
        with zipfile.ZipFile(self.profile, "w") as z:
            z.comment = binding(state, 4)
        self.w.profile_hash = digest(self.profile.read_bytes())
        return PlanningBank(
            "local",
            self.a,
            self.w.profile_hash,
            ((11,), (12,), (13,), (14,)),
            2,
            self.r.expires,
            True,
        )

    def verified_fixture(self, weak=False, paired=False, *, all_fields=False, limit=None, complete_cap=None):
        bank = replace(self.bank(), max_tokens=2, continuation_consent=True,
                       limit=limit if limit is not None else (4 if paired else 2))
        cal = Calibration(
            self.base,
            ("aa", "bb", "cc", "dd"),
            "public",
            continuation=Continuation(3, "line"),
        )
        h = (7,) * 64
        encoded = (h, *bank.prefixes, *(h + x for x in bank.prefixes))
        old = self.encode.side_effect
        self.encode.side_effect = lambda b, *args: (
            encoded if b is cal else old(b, *args)
        )
        key = LineEvidence(b"x", b"x", True)
        unknown = LineEvidence(None, None, True)
        rule = VerifiedPlanning(
            bank,
            self.w.generation,
            cal,
            cal.input_id(encoded),
            ("a", "a", "b", "b"),
            (key, unknown, key, key),
            (("a", 1),) if all_fields else (("a", 1), ("b", 1)),
            paired_contexts=paired,
            require_all_fields=all_fields,
            complete_decision_cap=complete_cap,
        )
        self.w = CheckpointWorker(
            self.d,
            self.base,
            self.root,
            python="unused",
            build=".",
            profile=self.profile,
            budget=1,
            batch_size=1,
            evaluate=self.evaluate,
            assessment=self.assessment,
            calibration=self.w.calibration,
            planning=bank,
            verified_planning=rule,
        )
        self.w._train = Mock(side_effect=AssertionError("unexpected fit"))
        good = _Response((8, 9), (b"x", b"\n"), None, True)
        bad = _Response((10, 9), (b"z", b"\n"), None, True)
        plain = [good, good, good, bad]
        cached = [bad if weak else good, good, good, good]

        def capture(b, *args, **kwargs):
            if b is cal:
                return {"plain": plain, "cached": cached, "header": cached}
            return self.baseline

        self.patch("slie_cpp.calibration.Calibration.capture", new=capture)
        return rule

    def test_complete_response_cap_prevents_partial_fit(self):
        rule = self.verified_fixture(paired=True, complete_cap=7)
        self.assertNotEqual(rule.input_id(), replace(rule, complete_decision_cap=None).input_id())
        for cap in (True, 3, 33):
            with self.assertRaises(ValueError):
                replace(rule, complete_decision_cap=cap)
        with self.assertRaises(ValueError):
            replace(rule, paired_contexts=False)
        with patch.object(PlanningBank, "trace", return_value=(((8,.2),(9,.8)),)*4):
            with self.assertRaisesRegex(PlanningRejected, "decision cap"):
                self.w.poll()
        report = self.w.last_verified_coverage["complete_responses"]
        self.assertEqual((report["required"], report["budget_gap"]), (8,1))
        self.w._train.assert_not_called()
        self.evaluate.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)

    def test_complete_response_cannot_dilute_risk_group_loss(self):
        self.verified_fixture(paired=True, complete_cap=8)
        def fit(root, rows):
            path = root / "candidate.gguf"
            path.write_bytes(b"next")
            return path
        self.w._train.side_effect = fit
        self.audit.side_effect = [
            {"confidence": {"passed": True}, "profile": {"count":8, "passed":True}},
            {"profile": {"count":4, "passed":False, "lost":[], "mean_nll_increase":.03}},
        ]
        with (patch.object(PlanningBank, "trace", return_value=(((8,.2),(9,.8)),)*4),
              self.assertRaisesRegex(EvidenceRejected,"risk-selected")):
            self.w.poll()
        self.assertEqual([r["target"] for r in self.audit.call_args.args[2]], [9]*4)
        self.evaluate.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)

    def test_complete_response_rejects_truncation(self):
        self.verified_fixture(paired=True, complete_cap=12)
        grades = dict(plain=["kept"]*4, cached=["kept"]*4)
        row = _Response((8,9,10), (b"x",b"y",b"\n"), None, True)
        captures = dict(plain=[row]*4, cached=[row]*4)
        with (patch.object(VerifiedPlanning,"_grade",return_value=(grades,captures)),
              patch.object(PlanningBank,"trace",return_value=(((8,.2),(9,.8)),)*4)):
            with self.assertRaisesRegex(PlanningRejected, "window"):
                self.w.poll()
        self.assertEqual(self.w.last_verified_coverage["complete_responses"]["truncated"],4)
        self.w._train.assert_not_called()

    def test_complete_response_worker_preserves_selected_contexts(self):
        self.verified_fixture(paired=True, complete_cap=8)
        self.w._align_native = True
        def inspect(root, rows):
            from slie_cpp.window_preview import validate, compare
            windows = self.w._trainer_windows
            validate(windows)
            selected = [r for group in windows["groups"].values() for r in group if r["selected"] == "all"]
            self.assertEqual(len(selected),4)
            expected = [(r["x"]+r["y"][:i],t) for r in selected for i,t in enumerate(r["y"])]
            self.assertCountEqual([(r["x"],r["target"]) for r in rows if r.get("guard")=="profile"],expected)
            self.assertEqual(compare(selected, [[(8,8,.2),(9,4,.8)]]*4)["selected"],4)
            raise RuntimeError("checked complete guards")
        self.w._train = Mock(side_effect=inspect)
        with patch.object(PlanningBank, "trace",return_value=(((8,.2),(9,.8)),)*4):
            with self.assertRaisesRegex(RuntimeError,"checked complete guards"):
                self.w.poll()
        self.assertIsNone(self.w._trainer_windows)

    def test_all_fields_budget_veto_before_tracing(self):
        rule = self.verified_fixture(paired=True, all_fields=True, limit=2)
        self.assertNotEqual(rule.input_id(), replace(rule, require_all_fields=False).input_id())
        with self.assertRaises(ValueError):
            replace(rule, require_all_fields=1)
        with patch.object(PlanningBank, "trace") as trace:
            with self.assertRaisesRegex(PlanningRejected, "budget for all fields"):
                self.w.poll()
            trace.assert_not_called()
        report = self.w.last_verified_coverage
        self.assertEqual(report["eligible"], 2)
        self.assertEqual(report["all_fields"], dict(required=True, minimum_decisions=4,
                         budget_gap=2, shortfalls=[], feasible=False))
        self.assertNotIn("selected", report)
        self.w._train.assert_not_called()
        self.evaluate.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)

    def test_explicit_sizing_can_cover_fields_only_within_cap(self):
        rule = self.verified_fixture(paired=True, all_fields=True, limit=2)
        args = (self.base, self.profile, Path("."), lambda: True)
        auth = dict(reserved=((23,),), scope="local", generation=self.w.generation)
        grades = dict(plain=["kept"]*4, cached=["kept"]*4)
        with patch.object(VerifiedPlanning, "_grade", return_value=(grades,None)):
            blocked, report = rule.cover_single_contexts(*args, **auth, max_decisions=3)
            self.assertIsNone(blocked)
            self.assertEqual(report["all_fields"]["budget_gap"],1)
            sized, report = rule.cover_single_contexts(*args, **auth, max_decisions=4)
            self.assertEqual(sized.bank.limit,4)
            self.assertEqual(rule.bank.limit,2)
            self.assertTrue(report["all_fields"]["feasible"])
            self.assertIsNotNone(sized.parent_grades)
            grades["cached"][0] = "both_incorrect"
            blocked, report = rule.cover_single_contexts(*args, **auth, max_decisions=4)
            self.assertIsNone(blocked)
            self.assertEqual(report["required"],5)
            self.assertEqual(report["all_fields"]["minimum_decisions"],5)

    def test_all_fields_selected_and_optional_gap_visible(self):
        rule = self.verified_fixture(paired=True, all_fields=True)
        args = (self.base, self.profile, Path("."), lambda: True)
        auth = dict(reserved=((23,),), scope="local", generation=self.w.generation)
        traces = (((8, 0.9), (9, 0.1)),) * 4
        with patch.object(PlanningBank, "trace", return_value=traces):
            plan, report = rule.prepare(*args, **auth)
            self.assertTrue(report["all_fields"]["feasible"])
            self.assertEqual(len(plan.rows()), 4)
            self.assertEqual(report["unrepresented"], [])
            for field in ("a","b"):
                self.assertEqual(report["selected"][field], dict(plain=1,cached=1,paired=1))
            optional = replace(rule, require_all_fields=False, bank=replace(rule.bank,limit=2))
            plan, report = optional.prepare(*args, **auth)
            self.assertEqual(len(plan.rows()), 2)
            self.assertTrue(report["passed"])
            self.assertFalse(report["all_fields"]["feasible"])
            self.assertEqual(report["unrepresented"], ["b"])

    def test_all_fields_retains_higher_minimum_and_distinguishes_shortfall(self):
        rule = self.verified_fixture(all_fields=True)
        grades = dict(plain=["kept"]*4, cached=["kept"]*2+["both_incorrect"]*2)
        rule = replace(rule, bank=replace(rule.bank,limit=3), minimums=(("a",2),))
        _, report = rule.coverage(grades)
        self.assertEqual(report["all_fields"]["minimum_decisions"],3)
        self.assertEqual(report["all_fields"]["budget_gap"],0)
        self.assertEqual(report["shortfalls"],["b"])
        self.assertFalse(report["passed"])

    def test_verified_shortfall_vetoes_before_fit(self):
        self.verified_fixture(weak=True)
        with self.assertRaisesRegex(PlanningRejected, "insufficient verified"):
            self.w.poll()
        self.w._train.assert_not_called()
        self.evaluate.assert_not_called()
        report = self.w.last_verified_coverage
        self.assertEqual(report["shortfalls"], ["a"])
        self.assertEqual(report["fields"]["a"]["plain"]["missing"], 1)
        self.assertIsNone(self.w.poll())
        self.assertEqual(self.p.active_digest, self.a)

    def test_verified_selects_only_paired_successes(self):
        self.verified_fixture()
        traces = tuple(((8, 0.9), (9, 0.1)) for _ in range(4))
        self.w._train = Mock(side_effect=RuntimeError("dry run"))
        with (
            patch.object(PlanningBank, "trace", return_value=traces),
            self.assertRaisesRegex(RuntimeError, "dry run"),
        ):
            self.w.poll()
        rows = self.w._train.call_args.args[1]
        self.assertEqual(
            [r["x"] for r in rows if r.get("guard") == "profile"], [[11], [13]]
        )

    def test_verified_preview_keeps_only_successes_and_discards_after_fit(self):
        rule = self.verified_fixture(paired=True)
        self.w._align_native = True
        trace = (((8,0.2),(9,0.8)),) * 4
        def inspect(root,rows):
            data = self.w._trainer_windows
            self.assertEqual(data["expires"],rule.bank.expires)
            self.assertEqual([r["x"][-1] for r in data["groups"]["plain"]],[11,13])
            self.assertEqual([r["x"][-1] for r in data["groups"]["header"]],[11,13,14])
            self.assertIsNone(data["groups"]["header"][-1]["selected"])
            self.assertEqual(sum(r.get("guard")=="profile" for r in rows),4)
            raise RuntimeError("checked preview")
        self.w._train = Mock(side_effect=inspect)
        with patch.object(PlanningBank,"trace",return_value=trace):
            with self.assertRaisesRegex(RuntimeError,"checked preview"):
                self.w.poll()
        self.assertIsNone(self.w._trainer_windows)

    def test_preview_requires_matching_unselected_header_success(self):
        self.verified_fixture(paired=True)
        self.w._align_native = True
        trace = (((8,0.2),(9,0.8)),) * 4
        changed = trace[:3]+(((11,0.2),(9,0.8)),)
        with patch.object(PlanningBank,"trace",side_effect=[trace,changed]):
            with self.assertRaisesRegex(ValueError,"planning trace disagrees"):
                self.w.poll()
        self.w._train.assert_not_called()

    def test_verified_paired_rows_use_each_contexts_riskiest_position(self):
        rule = self.verified_fixture(paired=True)
        plain = (((8, 0.9), (9, 0.1)),) * 4
        header = (((8, 0.2), (9, 0.8)),) * 4
        self.w._train = Mock(side_effect=RuntimeError("dry run"))
        with (
            patch.object(PlanningBank, "trace", side_effect=[plain, header]),
            self.assertRaisesRegex(RuntimeError, "dry run"),
        ):
            self.w.poll()
        rows = [r for r in self.w._train.call_args.args[1] if r.get("guard") == "profile"]
        self.assertEqual([r["x"] for r in rows],
                         [[11], [13], [7]*64+[11, 8], [7]*64+[13, 8]])
        self.assertEqual([r["target"] for r in rows], [8, 8, 9, 9])
        self.assertEqual(len(rows), rule.bank.limit)
        self.assertNotEqual(rule.input_id(), replace(rule, paired_contexts=False).input_id())
        with self.assertRaisesRegex(ValueError, "even"):
            replace(rule, bank=replace(rule.bank, limit=3))
        with self.assertRaisesRegex(ValueError, "minimums"):
            replace(rule, bank=replace(rule.bank, limit=2))

    def test_automatic_single_context_budget_and_grade_binding(self):
        rule = self.verified_fixture(weak=True, paired=True)
        rule = replace(rule, bank=replace(rule.bank, limit=2), minimums=(("b",1),))
        args = (self.base, self.profile, Path("."), lambda: True)
        auth = dict(reserved=((23,),), scope="local", generation=self.w.generation)
        for invalid in (True, 1, 3.5, 33):
            with self.assertRaises(ValueError):
                rule.cover_single_contexts(*args, **auth, max_decisions=invalid)
        with self.assertRaises(PermissionError):
            rule.cover_single_contexts(*args[:3], lambda: False, **auth, max_decisions=4)
        with self.assertRaisesRegex(PermissionError, "overlap"):
            rule.cover_single_contexts(*args, **{**auth,"reserved":((11,),)}, max_decisions=4)
        with patch.object(PlanningBank, "trace") as trace:
            blocked, report = rule.cover_single_contexts(*args, **auth, max_decisions=3)
            self.assertIsNone(blocked)
            self.assertFalse(report["passed"])
            self.assertEqual(report["required"], 4)
            sized, report = rule.cover_single_contexts(*args, **auth, max_decisions=4)
            trace.assert_not_called()
        self.assertTrue(report["passed"])
        self.assertEqual(sized.prompt_limit, rule.prompt_limit)
        self.assertEqual(sized.single_context_slots, 2)
        self.assertNotEqual(sized.input_id(), replace(sized, parent_grades=None).input_id())
        self.assertEqual(rule.bank.limit, 2)
        with self.assertRaises(ValueError):
            sized.cover_single_contexts(*args, **auth, max_decisions=4)
        traces = (((8, 0.9), (9, 0.1)),) * 4
        with patch.object(PlanningBank, "trace", side_effect=[traces, traces]):
            plan, report = sized.prepare(*args, **auth)
        self.assertEqual([r["x"] for r in plan.rows()], [[13], [11], [7]*64+[13], [7]*64+[14]])
        current = {"plain":list(plan.grades["plain"]), "cached":list(plan.grades["cached"])}
        current["plain"][0] = "both_incorrect"
        current["cached"][3] = "incomplete"
        report = plan.single_context_outcomes(current)
        for mode in ("plain","cached"):
            self.assertEqual(report[mode], dict(eligible=1,selected=1,lost_selected=1,lost_unselected=0))
        with self.assertRaisesRegex(ValueError,"incomplete context grades"):
            plan.single_context_outcomes({**current, "plain":[]})
        # Two single successes still exist, but they switched context.
        switched = {"plain":plan.grades["cached"], "cached":plan.grades["plain"]}
        with (patch.object(VerifiedPlanning, "_grade", return_value=(switched,None)),
              self.assertRaisesRegex(PermissionError, "grades changed")):
            sized.prepare(*args, **auth)
        self.w._train.assert_not_called()

    def test_automatic_single_context_preserves_paired_minimums(self):
        rule = self.verified_fixture(weak=True, paired=True)
        sized, report = rule.cover_single_contexts(self.base, self.profile, Path("."), lambda: True,
            reserved=((23,),), scope="local", generation=self.w.generation, max_decisions=10)
        self.assertIsNone(sized)
        self.assertEqual(report["shortfalls"], ["a"])
        self.assertEqual(report["capacity"], 4)

    def test_single_context_keeps_only_the_verified_side(self):
        rule = self.verified_fixture(paired=True)
        with self.assertRaisesRegex(ValueError, "single-context"):
            replace(rule, paired_contexts=False, single_context_slots=1)
        with self.assertRaisesRegex(ValueError, "minimums"):
            replace(rule, single_context_slots=2)
        with self.assertRaisesRegex(ValueError, "single-context"):
            replace(rule, single_context_slots=True)
        # One required pair plus two singles. The unknown answer cannot be used.
        rule = replace(rule, minimums=(("b", 1),), single_context_slots=2)
        self.assertNotEqual(rule.input_id(), replace(rule, single_context_slots=0).input_id())
        traces = (((8, 0.9), (9, 0.1)),) * 4
        with patch.object(PlanningBank, "trace") as trace:
            plan, report = rule.prepare(self.base, self.profile, Path("."), lambda: True,
                reserved=((23,),), scope="local", generation=self.w.generation)
            self.assertIsNone(plan)
            self.assertEqual(report["single_available"], 1)
            trace.assert_not_called()
        grades = {"plain": ["kept", "missing", "kept", "both_incorrect"],
                  "cached": ["both_incorrect", "kept", "kept", "kept"]}
        _, captures = rule._grade(self.base, (), lambda: True)
        captures["cached"][0] = captures["plain"][3]
        with (patch.object(VerifiedPlanning, "_grade", return_value=(grades, captures)),
              patch.object(PlanningBank, "trace", side_effect=[traces, traces])):
            plan, report = rule.prepare(self.base, self.profile, Path("."), lambda: True,
                reserved=((23,),), scope="local", generation=self.w.generation)
        self.assertTrue(report["passed"])
        self.assertEqual([r["x"] for r in plan.rows()], [[13], [11], [7]*64+[13], [7]*64+[14]])
        self.assertEqual(len(plan.rows()), rule.bank.limit)

    def test_verified_header_trace_must_match(self):
        self.verified_fixture(paired=True)
        plain = (((8, 0.9), (9, 0.1)),) * 4
        wrong = (((10, 0.9), (9, 0.1)),) * 4
        with (
            patch.object(PlanningBank, "trace", side_effect=[plain, wrong]),
            self.assertRaisesRegex(ValueError, "trace disagrees"),
        ):
            self.w.poll()
        self.w._train.assert_not_called()

    def test_verified_header_replay_has_independent_veto(self):
        rule = self.verified_fixture(paired=True)
        traces = (((8, 0.9), (9, 0.1)),) * 4
        with patch.object(PlanningBank, "trace", return_value=traces):
            plan, _ = rule.prepare(
                self.base, self.profile, Path("."), lambda: True, reserved=((23,),),
                scope="local", generation=self.w.generation,
            )
        with patch("slie_cpp.planning_guards._Plan.review",
                   side_effect=[{"passed": True}, {"passed": False}]):
            review = plan.review(self.base, self.base, self.a, Path("."), lambda: True)
        self.assertEqual(review["verified_losses"], {"plain": 0, "cached": 0})
        self.assertEqual(review["single_context"]["cached"],
                         dict(eligible=1, selected=0, lost_selected=0, lost_unselected=0))
        changed = {**plan.grades, "cached":list(plan.grades["cached"])}
        changed["cached"][3] = "both_incorrect"
        self.assertEqual(plan.single_context_outcomes(changed)["cached"]["lost_unselected"], 1)
        self.assertFalse(review["passed"])

    def test_verified_prevents_downgrade(self):
        rule = self.verified_fixture()
        self.w._verified_planning = None
        with self.assertRaisesRegex(PermissionError, "evidence changed"):
            self.w.poll()
        with self.assertRaisesRegex(PermissionError, "stale"):
            rule.bind(rule.bank, self.w.generation + 1, "public")
        with self.assertRaisesRegex(PermissionError, "overlap"):
            rule.prepare(
                self.base,
                self.profile,
                Path("."),
                lambda: True,
                reserved=((7,) * 64 + (11,),),
                scope="local",
                generation=self.w.generation,
            )

    def test_substituted_profile_inputs_rejected_before_scoring(self):
        bank = self.bank()
        self.w._planning = replace(bank, prefixes=bank.prefixes[::-1])
        with patch("slie_cpp.planning_guards.scores") as scores:
            with self.assertRaisesRegex(PermissionError, "profile inputs"):
                self.w.poll()
            scores.assert_not_called()
        self.w._train.assert_not_called()
        self.capture.assert_not_called()
        self.evaluate.assert_not_called()

    def test_profile_inputs_checked_at_registration(self):
        bank = self.bank()

        def register(planning):
            return CheckpointWorker(
                self.d,
                self.base,
                self.root,
                python="unused",
                build=".",
                profile=self.profile,
                budget=1,
                batch_size=1,
                evaluate=self.evaluate,
                assessment=self.assessment,
                calibration=self.w.calibration,
                planning=planning,
            )

        self.assertTrue(register(bank).current())
        with self.assertRaisesRegex(PermissionError, "profile inputs"):
            register(replace(bank, prefixes=bank.prefixes[:-1] + ((22,),)))
        with zipfile.ZipFile(self.profile, "a") as z:
            z.comment = b""
        legacy = replace(bank, profile=digest(self.profile.read_bytes()))
        with self.assertRaisesRegex(PermissionError, "profile inputs"):
            register(legacy)
        self.assertTrue(register(None).current())

    def test_planning_scope_and_private_default(self):
        bank = self.bank()
        self.assertNotIn("prefixes", repr(bank))
        for opts in (
            {"consent": False},
            {"expires": 0},
            {"expires": float("nan")},
            {"scope": "unknown"},
            {"profile": self.b},
            {"parent": self.b},
        ):
            self.w._planning = replace(bank, **opts)
            with self.assertRaises(PermissionError):
                self.w.poll()
        self.w._train.assert_not_called()

    def test_planning_disjoint_including_unselected_rows(self):
        bank = self.bank()
        with patch("slie_cpp.planning_guards.scores") as scores:
            for tokens in ((1,), (3,), (5,), (7,) * 64 + (5,), (21,)):
                self.w._planning = replace(bank, prefixes=bank.prefixes + (tokens,))
                with self.assertRaises(PermissionError):
                    self.w.poll()
            scores.assert_not_called()
        self.w._train.assert_not_called()

    def planning_review(self, observed):
        self.w._planning = replace(self.bank(), max_tokens=2, continuation_consent=True)

        def fit(root, rows):
            path = root / "candidate.gguf"
            path.write_bytes(b"next")
            return path

        self.w._train.side_effect = fit
        self.audit.return_value = {
            "confidence": {"passed": True},
            "profile": {"count": 2, "passed": True},
        }
        initial = [[(0, 8, 1)]] * 4
        second = [[(0, 9, 1)]] * 4
        verified = [[(8, 8, 0.1), (9, 9, 0.9)]] * 4
        self.patch(
            "slie_cpp.planning_guards.pieces",
            return_value={8: (False, b"x"), 9: (False, b"y")},
        )

        def score(path, seq, build):
            if path != self.base:
                return observed(verified)
            return next(batches)

        batches = iter((initial, second, verified))
        return self.patch("slie_cpp.planning_guards.scores", side_effect=score)

    def test_unselected_suffix_veto(self):
        def flip(rows):
            rows[3] = [(8, 8, 0.1), (9, 7, 0.9)]
            return rows

        score = self.planning_review(flip)
        with self.assertRaises(PlanningRejected):
            self.w.poll()
        self.assertEqual(score.call_count, 4)
        self.assertEqual(len(self.w._train.call_args.args[1]), 4)
        self.assertEqual(len(score.call_args.args[1]), 4)
        review = self.w.last_planning
        self.assertEqual(review["unselected_divergences"], 1)
        self.assertEqual(review["later"], 1)
        self.assertEqual(review["first"], 0)
        self.assertEqual(review["decisions"], 8)
        self.assertIsNone(self.w.last_calibration)
        self.capture.assert_not_called()
        self.evaluate.assert_not_called()
        action, inputs, counts, reviewed = self.p._journal.db.execute(
            "SELECT action,inputs,counts,reviewed FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertEqual((action, reviewed), ("reject_planning", self.b))
        self.assertNotEqual(inputs, prefix_id(self.encoding))
        self.assertEqual(json.loads(counts), review)
        self.assertTrue(all(type(v) in (int, bool) for v in review.values()))
        self.assertEqual(self.p.active_digest, self.a)
        self.assertFalse(self.artifacts[self.b].exists())
        self.assertIsNone(self.w.poll())

    def test_unchanged_planning_requires_calibration(self):
        self.planning_review(lambda rows: rows)
        self.capture.side_effect = [
            self.baseline,
            {**self.baseline, "plain": [(9, b"other")]},
        ]
        with self.assertRaises(CalibrationRejected):
            self.w.poll()
        self.assertTrue(self.w.last_planning["passed"])
        self.evaluate.assert_not_called()

    def test_revoke_during_full_bank_review(self):
        def revoke(rows):
            self.d.forget(self.guard)
            return rows

        self.planning_review(revoke)
        with self.assertRaises(PermissionError):
            self.w.poll()
        self.assertIsNone(self.w.last_planning)
        self.capture.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)

    def test_changed_profile_during_full_bank_review(self):
        def change(rows):
            self.profile.write_bytes(b"replacement")
            return rows

        self.planning_review(change)
        with self.assertRaisesRegex(PermissionError, "profile changed"):
            self.w.poll()
        self.assertIsNone(self.w.last_planning)
        self.evaluate.assert_not_called()

    def test_runtime_reports_planning_veto_and_recovers_parent(self):
        def changed(rows):
            rows[1] = [(8, 8, 0.1), (9, 7, 0.9)]
            return rows

        self.d.forget(self.guard)
        self.planning_review(changed)
        task = PublicTask("approved", 1, self.r.expires, True, "local", (1, 3, 4))
        proof = replace(self.r, ids=(3, 4), replay_only=True)
        self.patch(
            "slie_cpp.sequence_targets.subprocess.check_output", return_value="3\n"
        )
        runtime = LearningRuntime(self.w, [task], lambda *_: proof)

        async def run():
            runtime.start()
            try:
                obs = runtime.begin(
                    {
                        "special": False,
                        "temperature": 0,
                        "prompt": "approved",
                        "max_tokens": 1,
                    },
                    [],
                )
                obs.append(b"synthetic")
                runtime.complete(obs)
                async with asyncio.timeout(5):
                    while runtime._busy or not runtime.queue.empty():
                        await asyncio.sleep(0.01)
                self.assertEqual(
                    runtime.snapshot()["counts"],
                    {
                        "queued": 1,
                        "protected": 1,
                        "rejected": 1,
                        "planning_rejected": 1,
                    },
                )
                self.assertNotIn("divergences", json.dumps(runtime.snapshot()))
            finally:
                await runtime.close()

        asyncio.run(run())
        self.p.close()
        restored = self.open()
        self.assertEqual(restored.active_digest, self.a)
        self.assertEqual(restored.release_generation, 1)
        self.assertFalse(self.artifacts[self.b].exists())

    def test_planning_window_blocked_by_nested_reserved_input(self):
        self.w._planning = replace(self.bank(), max_tokens=3, continuation_consent=True)
        self.w._encoded += ((14, 99),)
        with patch("slie_cpp.planning_guards.scores") as scores:
            with self.assertRaisesRegex(PermissionError, "nested planning"):
                self.w.poll()
            scores.assert_not_called()
        self.w._train.assert_not_called()

    def test_planning_window_uses_verified_profile_and_native_audit(self):
        self.w._planning = replace(self.bank(), max_tokens=2, continuation_consent=True)
        initial = [[(0, 8, 1)]] * 4
        next_token = [[(0, 9, 1)]] * 4
        verified = [[(8, 8, 0.1), (9, 9, 0.9)]] * 4

        def fit(root, rows):
            path = root / "candidate.gguf"
            path.write_bytes(b"next")
            return path

        self.w._train.side_effect = fit
        self.audit.return_value = {
            "confidence": {"passed": True},
            "profile": {"count": 1, "passed": True},
        }
        with (
            patch(
                "slie_cpp.planning_guards.scores",
                side_effect=[initial, next_token, verified],
            ),
            patch("slie_cpp.planning_guards.pieces", return_value={8: (False, b"x")}),
            self.assertRaisesRegex(EvidenceRejected, "native guard regression"),
        ):
            self.w.poll()
        rows = self.w._train.call_args.args[1]
        self.assertEqual(
            rows[2:],
            [
                {"x": [i, 8], "target": 9, "guard": "profile", "repair": False}
                for i in (11, 13)
            ],
        )
        self.assertEqual(rows, self.audit.call_args.args[2])
        self.evaluate.assert_not_called()

    def test_sequence_controls_survive_planning_budget(self):
        _, tasks = self._sequence_runtime()
        for i, task in enumerate(tasks[:2]):
            self.d.collect(replace(self.r, ids=task.canonical[1:], replay_only=bool(i)))
        self.w._planning = replace(self.bank(), limit=1)
        initial = [[(0, i, 2.0)] for i in range(4, 8)]
        verified = [[(i, i, v)] for i, v in enumerate((0.4, 0.8, 0.5, 0.5), 4)]
        self.patch("slie_cpp.planning_guards.scores", side_effect=[initial, verified])
        del self.w._train  # Exercise serialization up to the subprocess boundary.
        captured = []

        def intercept(argv, **kwargs):
            self.assertEqual(argv[2], "slie_cpp.internal_debug")
            captured.append(json.loads(Path(argv[4]).read_bytes()))
            raise RuntimeError("stop before fit")

        with patch("slie_cpp.checkpoint_worker.subprocess.run", side_effect=intercept):
            with self.assertRaisesRegex(RuntimeError, "stop before fit"):
                self.w.poll()
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["model"], self.a)
        self.assertEqual(captured[0]["rows"], [
            {"x": [1], "target": 2, "repair": False, "guard": "confidence"},
            {"x": [1, 2], "target": 7, "repair": True},
            {"x": [1, 2, 7], "target": 8, "repair": False, "guard": "confidence"},
            {"x": [3], "target": 4, "repair": False, "guard": "confidence"},
            {"x": [3, 4], "target": 9, "repair": False, "guard": "confidence"},
            {"x": [3, 4, 9], "target": 8, "repair": False, "guard": "confidence"},
            {"x": [12], "target": 5, "repair": False, "guard": "profile"},
        ])

    def test_planning_bound_and_selection(self):
        bank = self.bank()
        for opts in (
            {"limit": 0},
            {"limit": True},
            {"limit": 5},
            {"prefixes": ((1,), (1,))},
            {"prefixes": ((1,), (True,))},
            {"prefixes": ((1,), ())},
            {"prefixes": tuple((x,) for x in range(1025))},
        ):
            with self.assertRaises(ValueError):
                replace(bank, **opts)
        initial = [[(0, i, 2.0)] for i in range(4, 8)]
        verified = [[(i, i, v)] for i, v in enumerate((0.4, 0.8, 0.5, 0.5), 4)]
        with patch("slie_cpp.planning_guards.scores", side_effect=[initial, verified]):
            guards = bank.decisions(self.base, self.root, Mock())
        self.assertEqual(
            guards,
            [
                {"x": [12], "target": 5, "repair": False, "guard": "profile"},
                {"x": [13], "target": 6, "repair": False, "guard": "profile"},
            ],
        )
        verified[0] = [(4, 3, 0.1)]
        with (
            patch("slie_cpp.planning_guards.scores", side_effect=[initial, verified]),
            self.assertRaises(ValueError),
        ):
            bank.decisions(self.base, self.root, Mock())

    def test_revoke_before_planning_verification(self):
        self.w._planning = self.bank()

        def revoke(*args):
            self.d.forget(self.guard)
            return [[(0, i, 2.0)] for i in range(4)]

        with patch("slie_cpp.planning_guards.scores", side_effect=revoke) as scores:
            with self.assertRaises(PermissionError):
                self.w.poll()
            scores.assert_called_once()
        self.w._train.assert_not_called()

    def test_missing_planning_audit_blocks_evaluation(self):
        self.w._planning = self.bank()

        def fit(root, rows):
            path = root / "candidate.gguf"
            path.write_bytes(b"next")
            return path

        self.w._train.side_effect = fit
        initial = [[(0, i, 2.0)] for i in range(4)]
        verified = [[(i, i, 0.2)] for i in range(4)]
        with (
            patch("slie_cpp.planning_guards.scores", side_effect=[initial, verified]),
            self.assertRaises(EvidenceRejected),
        ):
            self.w.poll()
        rows = self.w._train.call_args.args[1]
        self.assertEqual(
            [r.get("guard") for r in rows], [None, "confidence", "profile", "profile"]
        )
        self.assertEqual(self.audit.call_args.args[2], rows)
        self.evaluate.assert_not_called()
        self.assertEqual(self.p.active_digest, self.a)

    def test_changed_gain_target_blocks_worker_registration(self):
        changed = replace(self.assessment, targets=(
            *self.assessment.targets[:2], ("held_out", 6, b"different"),
        ))
        with self.assertRaisesRegex(ValueError, "prior independent gains"):
            self.next_worker(changed)
        self.assertEqual(self.p.active_digest, self.b)
        self.evaluate.assert_not_called()

    def test_previous_plain_repair_cannot_fill_new_repair_slot(self):
        with self.assertRaisesRegex(ValueError,"prior replay leaves too few repair roots"):
            self.next_worker(self.assessment)
        self.evaluate.assert_not_called()
        self.assertEqual(self.p.active_digest, self.b)

    def next_worker(self, assessment=None):
        self.assertEqual(self.w.poll(), self.b)
        self.p.retire(digest=self.a)
        self.evaluate.reset_mock()
        self.capture.reset_mock()
        d = Deployment(self.p, "local", mode="auto")
        d.collect(replace(self.r, replay_only=True))
        d.collect(replace(self.r, ids=(31, 7)))
        if assessment is None:
            h = self.assessment.encoded[0]
            roots = ((1,), (20,), (21,), (31,), (32,))
            self.assessment = replace(self.assessment,
                bank=replace(self.assessment.bank,prompts=("one","two","three","fresh","other")),
                targets=(*self.assessment.targets,("repair",7,b"d"),("held_out",8,b"e")),
                encoded=(h,*roots,*(h+x for x in roots)))
        worker = CheckpointWorker(
            d,
            self.artifacts[self.b],
            self.root,
            python="unused",
            build=".",
            profile=self.profile,
            budget=1,
            batch_size=1,
            evaluate=self.evaluate,
            assessment=assessment or self.assessment,
            calibration=self.w.calibration,
        )
        worker._train = Mock(side_effect=AssertionError("fit reached"))
        return worker

    def test_reference_conflict_prevents_fit_and_survives_restart(self):
        worker = self.next_worker()
        generation = self.p.release_generation
        self.capture.side_effect = [
            self.baseline,
            {**self.baseline, "plain": [(7, b"other")]},
        ]
        with self.assertRaises(ReferenceConflict):
            worker.poll()
        self.assertEqual(
            worker.last_preflight["conflicts"], {"plain": 1, "cached": 0, "header": 0}
        )
        self.assertIsNone(worker.last_calibration)
        self.assertIsNone(worker.poll())
        worker._train.assert_not_called()
        self.evaluate.assert_not_called()
        self.p.close()
        restored = self.open()
        self.assertEqual(restored.active_digest, self.b)
        self.assertEqual(restored.release_generation, generation)
        action, reviewed, counts = restored._journal.db.execute(
            "SELECT action,reviewed,counts FROM history ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertEqual((action, reviewed), ("reference_conflict", None))
        self.assertEqual(json.loads(counts), worker.last_preflight)
        self.assertNotIn("other", counts)

    def test_runtime_separates_reference_conflict_from_candidate_rejection(self):
        worker = self.next_worker()
        self.capture.side_effect = [
            self.baseline,
            {**self.baseline, "plain": [(7, b"other")]},
        ]
        self.assert_runtime_preflight(worker, "reference_conflict")

    def test_runtime_distinguishes_infeasible_assessment(self):
        worker = self.next_worker()
        self.readiness.side_effect = lambda panel, *args, **kw: {
            "passed": False,
            "inputs": digest(panel.manifest),
            "blockers": [
                ["complete", "parent", "plain", "retention", "no_correct_reference"]
            ],
        }
        self.assert_runtime_preflight(worker, "assessment_infeasible")

    def assert_runtime_preflight(self, worker, reason):
        task = PublicTask("approved", 1, self.r.expires, True, "local", (1, 11, 12))
        proof = replace(self.r, ids=(11, 12), replay_only=True)
        self.patch(
            "slie_cpp.sequence_targets.subprocess.check_output", return_value="11\n"
        )
        runtime = LearningRuntime(worker, [task], lambda *_: proof)

        async def run():
            runtime.start()
            try:
                obs = runtime.begin(
                    {
                        "special": False,
                        "temperature": 0,
                        "prompt": "approved",
                        "max_tokens": 1,
                    },
                    [],
                )
                obs.append(b"synthetic")
                runtime.complete(obs)
                async with asyncio.timeout(5):
                    while runtime._busy or not runtime.queue.empty():
                        await asyncio.sleep(0.01)
                self.assertEqual(
                    runtime.snapshot()["counts"],
                    {
                        "queued": 1,
                        "protected": 1,
                        "rejected": 1,
                        reason: 1,
                    },
                )
                self.assertNotIn("other", json.dumps(runtime.snapshot()))
                self.assertNotIn("no_correct_reference", json.dumps(runtime.snapshot()))
            finally:
                await runtime.close()

        asyncio.run(run())
        worker._train.assert_not_called()
        self.evaluate.assert_not_called()

    def test_reference_cache_mismatch_prevents_training(self):
        worker = self.next_worker()
        self.capture.return_value = {**self.baseline, "cached": [(7, b"other")]}
        with self.assertRaises(ReferenceConflict):
            worker.poll()
        self.assertEqual(
            worker.last_preflight["cache_mismatches"], {"original": 1, "parent": 1}
        )
        self.assertFalse(any(worker.last_preflight["conflicts"].values()))
        worker._train.assert_not_called()

    def test_revocation_during_reference_capture(self):
        worker = self.next_worker()

        def capture(*args, **kwargs):
            worker.closed = True
            return self.baseline

        self.capture.side_effect = capture
        with self.assertRaises(PermissionError):
            worker.poll()
        worker._train.assert_not_called()
        self.evaluate.assert_not_called()
        self.assertIsNone(worker.last_preflight)

    def test_reference_reuse_excludes_candidates_and_checks_model_identity(self):
        cache = ReferenceCache()
        bank = self.w.calibration
        parent = self.root / "parent"
        parent.write_bytes(b"parent")
        edited = self.root / "edit"
        edited.write_bytes(b"edit")
        args = (self.root, self.encoding, self.a, (parent, digest(b"parent")))
        config = {"references": cache, "generation": 2}
        first = bank.preflight(*args, **config)
        self.assertTrue(first["passed"])
        self.assertEqual(bank.preflight(*args, **config), first)
        self.assertEqual(self.capture.call_count, 2)
        for _ in range(2):
            report = bank.replay(*args, (edited, digest(b"edit")), **config)
            self.assertTrue(report["passed"])
        self.assertEqual(self.capture.call_count, 4)
        self.assertEqual(len(cache._answers), 2)
        parent.write_bytes(b"changed")
        with self.assertRaises(PermissionError):
            bank.preflight(*args, **config)

    def test_reference_key_replacement(self):
        cache = ReferenceCache()
        bank = self.w.calibration
        args = [bank, self.root, self.encoding, self.a, self.b, 2]
        for index, value in [
            (0, replace(bank, slots=2048)),
            (0, replace(bank, prompts=("different",))),
            (0, replace(bank, header="other")),
            (1, Path("different")),
            (2, ((1,),)),
            (3, digest(b"original")),
            (4, digest(b"later")),
            (5, 3),
        ]:
            refs = cache.bind(*args)
            refs[self.b]["plain"] = ((7, b"old"),)
            alternate = args.copy()
            alternate[index] = value
            self.assertFalse(any(cache.bind(*alternate).values()))
            self.assertFalse(any(cache.bind(*args).values()))


class PublicCalibration(unittest.TestCase):
    def test_prefix_boundary_and_tokenization(self):
        bank = Calibration(Path("base"), ("x",), "header")
        with patch("slie_cpp.calibration.subprocess.check_output") as encode:
            encode.return_value = "1 " * 64 + "\n2\n" + "1 " * 64 + "2\n"
            self.assertEqual(bank.encode(bank.original, Path("."))[1], (2,))
            for invalid in (
                "1\n2\n1 2\n",
                "1 " * 64 + "\n2\n3 2\n",
                "1 " * 64 + "\n2\n2\n",
                "1\n",
            ):
                encode.return_value = invalid
                with self.assertRaises(ValueError):
                    bank.encode(bank.original, Path("."))

    def test_missing_prompts(self):
        for prompts in ((), [], ("",), ("bad\0prompt",), (1,)):
            with self.assertRaises(ValueError):
                Calibration(Path("base"), prompts, "header")

    def test_cancel_between_native_ticks(self):
        bank = Calibration(Path("base"), ("sample",), "header")
        encoded = ((7,) * 64, (1,), (7,) * 64 + (1,))
        authorize = Mock(side_effect=[None, None, PermissionError("revoked")])
        with patch("slie_cpp.calibration.Engine") as factory:
            engine = factory.return_value.__enter__.return_value
            engine.stats.return_value = {"resident": 0}
            engine.tick.return_value = []
            with self.assertRaisesRegex(PermissionError, "revoked"):
                bank.capture(bank.original, encoded, authorize)
            engine.tick.assert_called_once()
            factory.return_value.__exit__.assert_called_once()

    def test_uncached_request_cannot_claim_prefix_hits(self):
        bank = Calibration(Path("base"), ("sample",), "header")
        encoded = ((7,) * 64, (1,), (7,) * 64 + (1,))
        with patch("slie_cpp.calibration.Engine") as factory:
            engine = factory.return_value.__enter__.return_value
            engine.stats.return_value = {"resident": 0}
            engine.submit.return_value = 2
            engine.tick.return_value = [
                Mock(id=2, finish=True, generated=1, cached_tokens=64, prompt_tokens=1)
            ]
            with self.assertRaisesRegex(ValueError, "invalid calibration completion"):
                bank.capture(bank.original, encoded)

    def test_continuation_policy_and_cache_identity(self):
        for n, stop in ((True, "line"), (1, "line"), (257, "eos"), (2, "unknown")):
            with self.assertRaises(ValueError):
                Continuation(n, stop)
        bank = Calibration(Path("base"), ("x",), "header")
        with self.assertRaises(ValueError):
            replace(bank, prompts=("x",) * 65, continuation=Continuation(256, "line"))
        cache = ReferenceCache()
        identities = set()
        for policy in (
            None,
            Continuation(3, "eos"),
            Continuation(3, "line"),
            Continuation(4, "line"),
        ):
            current = replace(bank, continuation=policy)
            identities.add(current.input_id(((1, 2),)))
            args = (current, Path("."), ((1, 2),), "base", "base", 1)
            cached = cache.bind(*args)["base"]
            self.assertEqual(cached, {})
            cached["cached"] = True
            self.assertTrue(cache.bind(*args)["base"]["cached"])
        self.assertEqual(len(identities), 4)

    def test_continuation_capacity(self):
        bank = Calibration(Path("base"), ("x",), "header", 66, Continuation(2, "line"))
        with patch(
            "slie_cpp.calibration.subprocess.check_output",
            return_value="1 " * 64 + "\n2\n" + "1 " * 64 + "2\n",
        ):
            with self.assertRaisesRegex(ValueError, "capacity"):
                bank.encode(bank.original, Path("."))

    def test_continuation_revoked_after_first_piece(self):
        bank = Calibration(
            Path("base"), ("x",), "header", continuation=Continuation(3, "line")
        )
        encoded = ((7,) * 64, (1,), (7,) * 64 + (1,))
        with patch("slie_cpp.calibration.Engine") as factory:
            engine = factory.return_value.__enter__.return_value
            engine.stats.return_value = {"resident": 0}
            engine.submit.return_value = 2
            engine.tick.return_value = [
                Mock(
                    id=2,
                    token=1,
                    piece=b"x",
                    generated=1,
                    cached_tokens=0,
                    prompt_tokens=1,
                    finish=None,
                )
            ]

            def authorize():
                if engine.tick.called:
                    raise PermissionError("withdrawn")

            with self.assertRaisesRegex(PermissionError, "withdrawn"):
                bank.capture(bank.original, encoded, authorize)
            engine.tick.assert_called_once()
            factory.return_value.__exit__.assert_called_once()
