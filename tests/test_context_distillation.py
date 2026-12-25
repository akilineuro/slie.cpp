"""Local host-controlled context teacher. No model or live input required."""

import math
import unittest
from unittest.mock import patch

from slie_cpp import context_distillation as cd
from slie_cpp.evaluation.checkpoint import canonical


def tokens(texts):
    return [list(t.encode()) for t in texts]


class ContextTeacher(unittest.TestCase):
    def setUp(self):
        self.data = {
            "scope": "lab",
            "model": "parent",
            "expires": 2_000_000_000,
            "header": "header\n",
            "sources": {"a": "specification\n"},
            "source_ids": {"a": cd.identity("specification\n")},
            "splits": {
                "train": [{"skill": "a", "prompt": "question", "answer": " x\n"}],
                "held": [{"prompt": "blind", "answer": " y\n"}],
            },
        }
        self.calls = []
        self.opts = {
            "admit": lambda _: True,
            "scope": "lab",
            "tokenize": tokens,
            "authorize": lambda *_: True,
            "verify": lambda *_: True,
        }
        self.change = lambda *args: None

    def score(self, model, seq, build, *, serial):
        self.calls.append(serial)
        scored = []
        for x, y in seq:
            prompt = bytes(x)
            self.assertNotIn(b"blind", prompt)
            teacher = b"specification" in prompt
            row = [(t, t, 0.2 if serial else 0.1) for t in y]
            if not teacher:
                row[-1] = (10, 9, 2.0)
            self.change(row, teacher, serial, prompt.startswith(b"header"))
            scored.append(row)
        return scored

    def evaluate(self, **kwargs):
        approved = cd.identity(canonical(self.data).decode())
        with (
            patch.object(cd, "scores", self.score),
            patch.object(cd, "sha", return_value="parent"),
            patch.object(
                cd,
                "pieces",
                side_effect=lambda m, b, ids: {t: (False, bytes([t])) for t in ids},
            ),
        ):
            return cd.compare(
                self.data, None, None, **{"approved": approved, **self.opts, **kwargs}
            )

    def test_complete_line_and_confidence(self):
        reports, targets = self.evaluate()
        self.assertEqual(self.calls, [False, True])
        self.assertTrue(reports[0]["eligible"])
        self.assertEqual(
            [bytes(t.prompt) for t in targets], [b"question", b"header\nquestion"]
        )
        for t in targets:
            self.assertEqual(bytes(t.answer), b" x\n")
            self.assertEqual(t.probabilities, (math.exp(-0.2),) * 3)

    def test_invalid_grant(self):
        for options in (
            {"scope": "other"},
            {"approved": "unbound"},
            {"verify": lambda *_: False},
            {"authorize": lambda *_: False},
        ):
            with self.assertRaises(PermissionError):
                self.evaluate(**options)
        for key, value in (
            ("expires", 1),
            ("source_ids", {"a": "wrong"}),
            ("model", "other"),
        ):
            with (
                patch.dict(self.data, {key: value}),
                self.assertRaises(PermissionError),
            ):
                self.evaluate()
        self.assertEqual(self.calls, [])

    def test_revocation(self):
        with self.assertRaises(PermissionError):
            self.evaluate(authorize=lambda *_: not self.calls)
        self.assertEqual(self.calls, [False])

    def test_overlap(self):
        for prompt in (" Question ", "question ", "question x", "specification"):
            self.data["splits"]["held"][0]["prompt"] = prompt
            with self.assertRaises(ValueError):
                self.evaluate()
        self.assertEqual(self.calls, [])

    def test_one_context_or_schedule_fails(self):
        for pos in range(3):

            def fail(row, teacher, serial, header, pos=pos):
                if teacher and serial and header:
                    row[pos] = (row[pos][0], 9, 1.0)

            self.change = fail
            self.assertEqual(self.evaluate()[1], ())

    def test_correct_base_or_negative_gain(self):
        for already_correct in (True, False):

            def alter(row, teacher, serial, header, already_correct=already_correct):
                if not teacher and already_correct:
                    row[-1] = (10, 10, 1.0)
                if teacher and not already_correct:
                    row[-1] = (10, 10, 5.0)

            self.change = alter
            self.assertEqual(self.evaluate()[1], ())

    def test_nonfinite(self):
        self.change = lambda row, *_: row.__setitem__(-1, (10, 10, float("nan")))
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_bank_veto_withholds_partial_targets(self):
        for result in (False, 1, None):
            diagnostics, targets = self.evaluate(admit=lambda _, result=result: result)
            self.assertTrue(diagnostics[0]["eligible"])
            self.assertEqual(targets, ())

    def test_revocation_during_admission(self):
        allowed = True

        def revoke(_):
            nonlocal allowed
            allowed = False
            return True

        with self.assertRaises(PermissionError):
            self.evaluate(admit=revoke, authorize=lambda *_: allowed)

    def test_header_cannot_supply_source(self):
        self.data["header"] = self.data["sources"]["a"]
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_coverage_needs_both_branches(self):
        from experiments.source_teacher import accepts, protocol

        data = protocol()
        diagnostics = [
            {
                "eligible": True,
                "contexts": {
                    "plain": [{"source": True}] * 2,
                    "header": [{"source": True}] * 2,
                },
            }
            for _ in data["splits"]["train"]
        ]
        self.assertTrue(accepts(data, diagnostics))
        for row, diagnostic in zip(data["splits"]["train"], diagnostics, strict=True):
            if row["skill"] == "case" and row["arguments"][2]:
                diagnostic["eligible"] = False
        self.assertFalse(accepts(data, diagnostics))
