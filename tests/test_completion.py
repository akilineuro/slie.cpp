"""Exact greedy response gates, stop reasons and cache equivalence."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from slie_cpp import Event
from slie_cpp.calibration import Calibration
from slie_cpp.evaluation.checkpoint import Assessment, Completion, eligible
from slie_cpp.evaluation.completion import _generate
from slie_cpp.evaluation.engine import sha


class Streams(unittest.TestCase):
    def generate(self, pieces, finish, *, mode="line", authorize=None, cancel=True):
        engine = Mock()
        engine.submit.return_value = 1
        engine.cancel.return_value = cancel
        engine.tick.side_effect = [
            [Event(1, piece, i, 2, i, finish if i == len(pieces) else None, 64)]
            for i, piece in enumerate(pieces, 1)
        ]
        policy = Completion((b"xy",), len(pieces) + (finish is None), mode)
        return _generate(engine, "test", 2, 64, policy, authorize)

    def test_termination(self):
        self.assertEqual(self.generate([b"x", b"y"], "length")[-2:], (b"xy", False))
        self.assertEqual(
            self.generate([b"x", b"y", b""], "stop", mode="eos")[-2:], (b"xy", True)
        )
        self.assertEqual(
            self.generate([b"x", b"y\nrest"], "length")[-2:], (b"xy", True)
        )
        self.assertEqual(
            self.generate([b"x", b"y\nrest"], "length", mode="eos")[-2:],
            (b"xy\nrest", False),
        )
        self.assertEqual(self.generate([b"x", b"y\n"], None)[-2:], (b"xy", True))
        with self.assertRaisesRegex(ValueError, "failed to stop"):
            self.generate([b"x", b"y\n"], None, cancel=False)
        with self.assertRaises(ValueError):
            self.generate([b"x"], "stop")

    def test_revoked_between_tokens(self):
        auth = Mock(side_effect=[None, PermissionError("revoked")])
        with self.assertRaises(PermissionError):
            self.generate([b"x", b"y"], "length", authorize=auth)

    def test_invalid_policy(self):
        for args in [
            ((b"x",), True),
            ((b"x",), 257),
            ((b"x",), 0),
            ((b"",), 2),
            ((b"x\n",), 2, "line"),
            ((b"x",), 2, "length"),
            ((b"x" * 65537,), 1),
            ((b"\xff",), 1),
        ]:
            with self.assertRaises(ValueError):
                Completion(*args)


class CompletionPanel(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = []
        for name in ("original", "parent", "candidate"):
            path = Path(tmp.name) / name
            path.write_text(name)
            self.paths.append((path, sha(path)))
        self.header = (7,) * 64
        self.ids = (
            self.header,
            (1,),
            (2,),
            (3,),
            self.header + (1,),
            self.header + (2,),
            self.header + (3,),
        )
        self.bank = Calibration(self.paths[0][0], ("x", "y", "z"), "header")
        self.policy = Completion((b"xx", b"yy", b"zz"), 3, "line")
        self.panel = Assessment(
            self.bank,
            (("repair", 1, b"x"), ("retention", 2, b"y"), ("held_out", 3, b"z")),
            self.ids,
            self.paths[0][1],
            self.policy,
        )

    def test_manifest(self):
        for policy in (
            None,
            replace(self.policy, stop="eos"),
            replace(self.policy, max_tokens=4),
            replace(self.policy, answers=(b"xx", b"yy", b"zzx")),
        ):
            self.assertNotEqual(
                self.panel.manifest, replace(self.panel, completion=policy).manifest
            )
        for policy in (Completion((b"x",), 2), Completion((b"x", b"y", b"t"), 2)):
            with self.assertRaises(ValueError):
                replace(self.panel, completion=policy)
        with self.assertRaises(ValueError):
            replace(self.panel, bank=replace(self.bank, slots=66))

    def run_panel(self, change=None):
        def factory(path, **kw):
            engine = Mock()
            hits = 64 if kw["public_prefix"] else 0
            engine.stats.return_value = {"resident": hits}

            def submit(prompt, limit):
                heading = prompt.startswith("header")
                text = prompt[-1]
                good = text == "y" or path.name == "candidate"
                token = "xyz".index(text) + 1 if good else 5
                piece = text.encode() if good else b"?"
                seq = [(token, piece, None), (8, piece, None), (7, b"", "stop")]
                if change:
                    seq = change(path.name, text, heading, hits, seq)
                engine.tick.side_effect = [
                    [Event(1, b, t, 65 if heading else 1, i, f, hits)]
                    for i, (t, b, f) in enumerate(seq, 1)
                ]
                return 1

            engine.submit.side_effect = submit
            context = Mock()
            context.__enter__ = Mock(return_value=engine)
            context.__exit__ = Mock(return_value=False)
            return context

        with (
            patch.object(Calibration, "encode", return_value=self.ids),
            patch("slie_cpp.evaluation.completion.Engine", side_effect=factory),
        ):
            return self.panel.measure(".", *self.paths[1:])

    def test_correct_starts_do_not_mask_wrong_or_truncated_endings(self):
        self.assertTrue(self.run_panel()["passed"])
        for last in [(7, b"", "length"), (7, b"!", "length")]:

            def change(name, text, heading, hits, seq, last=last):
                if name == "candidate" and text == "y":
                    return [*seq[:-1], last]
                return seq

            result = self.run_panel(change)
            self.assertTrue(eligible(result["first_token"]["parent"]))
            self.assertFalse(result["passed"])
            self.assertEqual(
                result["comparisons"]["original"]["plain"]["retention"], [[True, False]]
            )

    def test_same_grade_different_cached_stream(self):
        def change(name, text, heading, hits, seq):
            if hits:
                return [seq[0], (17, seq[1][1], None), seq[2]]
            return seq

        with self.assertRaisesRegex(ValueError, "cache mismatch"):
            self.run_panel(change)

    def test_complete_gain_requires_first_token_gain(self):
        def change(name, text, heading, hits, seq):
            if text == "x" and name == "original":
                return [(1, b"x", None), *seq[1:]]
            return seq

        result = self.run_panel(change)
        self.assertTrue(eligible(result["comparisons"]["original"]))
        self.assertFalse(eligible(result["first_token"]["original"]))
        self.assertFalse(result["passed"])
