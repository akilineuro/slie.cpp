"""Synthetic shadow evidence. No engine or release authority is required."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from slie_cpp.calibration import Calibration, Continuation, _Response
from slie_cpp.evaluation.engine import sha
from slie_cpp.shadow import ShadowPanel


class ShadowChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "parent"
        self.base.write_bytes(b"parent")
        self.pair = self.base, sha(self.base)
        self.bank = Calibration(
            self.base,
            ("synthetic query",),
            "header",
            continuation=Continuation(8, "line"),
        )
        header = (11,) * 64
        self.tokens = (header, (4,), header + (4,))
        self.encode = self.enterContext(
            patch.object(Calibration, "encode", return_value=self.tokens)
        )
        self.panel = ShadowPanel.freeze(self.bank, self.root, self.pair[1])
        self.answer = _Response((5, 6), (b"private fixture", b"\n"), None, True)
        self.rows = {mode: [self.answer] for mode in ("plain", "cached", "header")}
        self.capture = self.enterContext(
            patch.object(Calibration, "capture", return_value=self.rows)
        )

    def replay(self, authorize=lambda: True):
        return self.panel.replay(self.root, self.pair, self.pair, authorize=authorize)

    def test_preflight_uses_only_parent_and_replay_remains_independent(self):
        control = self.panel.preflight(self.root, self.pair, authorize=lambda: True)
        self.assertTrue(control["passed"])
        self.assertNotIn("candidate", control)
        self.assertNotIn("private fixture", json.dumps(control))
        self.assertEqual(self.capture.call_count, 1)
        self.capture.return_value = {**self.rows, "header": [replace(self.answer, ids=(5,7))]}
        self.assertFalse(self.replay()["passed"])
        self.assertEqual(self.capture.call_count, 3)

    def test_preflight_detects_inconsistent_cache_and_requires_authority(self):
        with self.assertRaises(PermissionError):
            self.panel.preflight(self.root, self.pair, authorize=lambda: False)
        self.capture.assert_not_called()
        self.capture.return_value = {**self.rows, "header": [replace(self.answer, ids=(5,7))]}
        control = self.panel.preflight(self.root, self.pair, authorize=lambda: True)
        self.assertFalse(control["passed"])
        self.assertEqual(control["cache_mismatches"], 1)
        with self.assertRaises(ValueError):
            self.panel.replay(self.root, self.pair, None, authorize=lambda: True)

    def test_fresh_control_captures_and_no_raw_text(self):
        report = self.replay()
        self.assertTrue(report["passed"])
        self.assertEqual(self.capture.call_count, 2)
        self.assertNotIn("private fixture", json.dumps(report))
        self.assertNotIn("synthetic query", json.dumps(report))
        self.assertNotEqual(
            self.panel.identity,
            replace(
                self.panel,
                bank=replace(self.bank, continuation=Continuation(9, "line")),
            ).identity,
        )

    def test_incomplete_or_cache_drift_even_when_both_models_agree(self):
        cutoff = replace(self.answer, stopped=False, finish="length")
        self.capture.return_value = {**self.rows, "plain": [cutoff]}
        report = self.replay()
        self.assertFalse(report["passed"])
        self.assertEqual(report["cutoffs"]["candidate"]["plain"], 1)
        self.capture.return_value = {
            **self.rows,
            "header": [replace(self.answer, ids=(5, 7))],
        }
        report = self.replay()
        self.assertFalse(report["passed"])
        self.assertFalse(any(report["changes"].values()))
        self.assertEqual(report["cache_mismatches"], {"parent": 1, "candidate": 1})
        self.capture.return_value = {**self.rows, "cached": []}
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.replay()

    def test_authority_and_model_identity(self):
        with self.assertRaises(PermissionError):
            self.replay(lambda: False)
        self.capture.assert_not_called()
        self.encode.return_value = self.tokens[::-1]
        with self.assertRaisesRegex(PermissionError, "tokenizer"):
            self.replay()
        self.encode.return_value = self.tokens

        def change(*args):
            self.base.write_bytes(b"changed")
            return self.rows

        self.capture.side_effect = change
        with self.assertRaisesRegex(PermissionError, "artifact"):
            self.replay()

    def test_nested_inputs_in_both_directions(self):
        self.panel.separate(((3,), (5,)))
        for rows in (((4,),), ((4, 5),), ((11,), (11, 1))):
            with self.assertRaisesRegex(PermissionError, "shadow input"):
                self.panel.separate(rows)
