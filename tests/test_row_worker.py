"""Output edits from the authorized batch, independent of the numerical backend."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from slie_cpp.checkpoint_worker import PlanningRejected
from slie_cpp.deployment import EvidenceRejected
from slie_cpp.evaluation.engine import sha
from slie_cpp.row_worker import RowCheckpointWorker
from slie_cpp.row_trainer import decisions


class RowProposal(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        w = self.worker = object.__new__(RowCheckpointWorker)
        w.model = self.root / "parent"
        w.model.write_bytes(b"parent")
        w.parent = sha(w.model)
        w.profile = self.root / "profile"
        w.profile.write_bytes(b"profile")
        w.profile_hash = sha(w.profile)
        w.python, w.build, w.generation = "python", self.root, 5
        w.manifest, w.budget = b"manifest", 32
        w.current = Mock(return_value=True)
        w._deployment = SimpleNamespace(_deadline=12)
        w._trainer_fds = (13,)
        self.rows = [dict(x=[1], target=4, repair=True),
                     dict(x=[2], target=6, repair=False, guard="confidence"),
                     dict(x=[3], target=7, repair=False, guard="profile")]
        engine = self.start("Engine")
        engine.return_value.__enter__.return_value.model_layout.return_value = SimpleNamespace(
            hidden=32, vocab=8, tied_output=False, output_tensor="out",
            tensors={"out": SimpleNamespace(dtype="Q8_0", shape=(32, 8))})
        self.run = self.start("subprocess.run")
        self.run.side_effect = self.export
        self.scope = self.start("verify_export")
        self.scope.side_effect = lambda a,b,c,d,t: dict(parent=c, candidate=d, control=c)

    def start(self, name):
        stub = patch("slie_cpp.row_worker." + name)
        self.addCleanup(stub.stop)
        return stub.start()

    def export(self, args, **kwargs):
        source, request = args[-2:]
        self.assertEqual(kwargs["pass_fds"], (13,))
        self.assertEqual(sha(source), request)
        self.assertEqual(json.loads(source.read_bytes())["generation"], 5)
        path = self.root / "candidate.gguf"
        path.write_bytes(b"candidate")
        (self.root / "receipt.json").write_text(json.dumps(dict(request=request, candidate=sha(path))))
        return Mock(returncode=0)

    def test_only_repairs_authorize_writes(self):
        self.assertEqual(decisions(self.rows), ([([1], 4)], [[2], [3]]))
        self.worker._train(self.root, self.rows)
        self.assertEqual(self.scope.call_args.args[-1], [4])
        self.assertEqual(self.worker.last_conversion["control"], self.worker.parent)

    def test_predicted_change_does_not_attempt_export_review(self):
        from slie_cpp.row_trainer import GUARD_CHANGE
        self.run.side_effect = None
        self.run.return_value = Mock(returncode=GUARD_CHANGE)
        with self.assertRaisesRegex(PlanningRejected, "winner change"):
            self.worker._train(self.root, self.rows)
        self.assertEqual(self.worker.last_step_rejection, {"predicted_guard_change": True})
        self.scope.assert_not_called()

    def test_over_budget_before_process(self):
        self.worker.budget = 31
        with self.assertRaises(PlanningRejected):
            self.worker._train(self.root, self.rows)
        self.run.assert_not_called()

    def test_role_conflict(self):
        self.rows[1]["repair"] = True
        with self.assertRaises(ValueError):
            self.worker._train(self.root, self.rows)
        self.run.assert_not_called()

    def test_generation_changed_during_export(self):
        self.worker.current.side_effect = [True, False]
        with self.assertRaises(PermissionError):
            self.worker._train(self.root, self.rows)

    def test_receipt_substitution(self):
        def wrong(args, **kwargs):
            ret = self.export(args, **kwargs)
            (self.root / "candidate.gguf").write_bytes(b"other")
            return ret
        self.run.side_effect = wrong
        with self.assertRaises(EvidenceRejected):
            self.worker._train(self.root, self.rows)
        self.scope.assert_not_called()

    def test_conversion_replays_identical_parent_under_both_scoring_levels(self):
        w = self.worker
        path = w._train(self.root, self.rows)
        panel = Mock()
        def result(candidate, win):
            pairs = {role: {mode: dict(repair=[[False, win]], held_out=[[False, win]],
                                       retention=[[True, True]]) for mode in ("plain","catalog")}
                     for role in ("parent", "original")}
            return dict(models=dict(parent=w.parent, original=w.parent, candidate=candidate),
                        inputs=hashlib.sha256(w.manifest).hexdigest(),
                        comparisons=pairs, first_token=pairs)
        panel.measure.return_value = result(w.parent, False)
        authorize = Mock()
        measured = result(sha(path), True)
        credit = w._conversion_credit(panel, measured, path, sha(path), authorize)
        self.assertTrue(credit["sufficient"])
        parent = (w.model, w.parent)
        panel.measure.assert_called_once_with(w.build, parent, parent, authorize=authorize)
        w.generation += 1
        with self.assertRaises(EvidenceRejected):
            w._conversion_credit(panel, measured, path, sha(path), authorize)
