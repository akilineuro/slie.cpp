"""Stored synthetic row review never issues approval or bypasses calibration."""
import hashlib
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from slie_cpp.checkpoint_worker import CalibrationRejected, CheckpointWorker
from slie_cpp.deployment import EvidenceRejected


class RowScreen(unittest.TestCase):
    def setUp(self):
        self.paths = {"original": "base", "parent": "a", "candidate": "b"}
        self.bank = Mock(original=Path("base"))
        self.bank.replay.return_value = dict(models=self.paths, passed=True)
        self.panel = Mock(original="base", bank=self.bank, manifest=b"panel",
                          instruction_pairs=None, retention_domains=None, domain_minimums=None)
        def results():
            return {role: {mode: dict(repair=[[False, True]], retention=[[True, True]],
                                     held_out=[[False, True]])
                           for mode in ("plain", "catalog")} for role in ("parent", "original")}
        self.data = dict(models=self.paths, inputs=hashlib.sha256(b"panel").hexdigest(),
                         comparisons=results(), first_token=results(), passed=True)
        self.panel.measure.return_value = self.data
        self.authorize = Mock(return_value=None)
        for name, fn in (("slie_cpp.row_audit.verify_export", Mock(return_value={})),
                         ("slie_cpp.checkpoint_worker.sha", lambda path: path.name)):
            stub = patch(name, fn)
            stub.start()
            self.addCleanup(stub.stop)

    def screen(self):
        return CheckpointWorker.screen_rows(
            Path("build"), (Path("a"), "a"), (Path("b"), "b"), targets=[1],
            calibration=self.bank, encoded=((1,),), assessment=self.panel,
            authorize=self.authorize)

    def test_clean_screen_is_only_a_preflight(self):
        result = self.screen()
        self.assertIsNone(result["veto"])
        self.assertEqual(set(result), {"measured", "scope", "calibration", "veto"})

    def test_only_full_answer_regressed_with_prefix(self):
        pairs = self.data["comparisons"]
        pairs["original"]["catalog"]["held_out"] = [[False, False], [False, True]]
        pairs["parent"]["catalog"]["held_out"] = [[True, False], [False, True]]
        self.assertEqual(self.screen()["veto"]["inherited_losses"],
                         {"comparisons": {"catalog": {"held_out": 1}}})

    def test_inconsistent_candidate_decisions_veto(self):
        self.data["first_token"]["parent"]["plain"]["held_out"] = [[False, False]]
        self.assertIsNotNone(self.screen()["veto"])

    def test_calibration_stops_assessment(self):
        self.bank.replay.return_value["passed"] = False
        with self.assertRaises(CalibrationRejected):
            self.screen()
        self.panel.measure.assert_not_called()

    def test_reject_mixed_runs(self):
        self.data["models"] = dict(self.paths, parent="wrong")
        with self.assertRaises(EvidenceRejected):
            self.screen()

    def test_authorization_revoked_after_capture(self):
        self.authorize.side_effect = [None, PermissionError("revoked")]
        with self.assertRaises(PermissionError):
            self.screen()
