"""Offline evaluation invariants. No network, models, or GPU required."""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp.evaluation.engine import compare, evaluate, read_capture, sha
from slie_cpp.evaluation.public import load_source, question
from slie_cpp.evaluation.report import rotations


class PublicEvaluation(unittest.TestCase):
    def setUp(self):
        self.case = {
            "id": "arc/1",
            "field": "arc",
            "suite": "arc",
            "gold": "B",
            "kind": "choice",
            "letters": "ABC",
        }
        self.good = {"text": "B", "ids": [33], "logits": [1.0, 4.0, 3.0, 0.0, 0.0, 2.0]}
        self.bad = {
            "text": "To",
            "ids": [900],
            "logits": [1.0, 4.0, 3.0, 0.0, 0.0, 6.0],
        }

    def test_label_normalization(self):
        arc = question(
            "arc",
            {
                "question": "test",
                "choices": {
                    "label": ["4", "3", "2", "1"],
                    "text": ["d", "c", "b", "a"],
                },
                "answerKey": "3",
            },
        )
        self.assertEqual(arc["gold"], "B")
        self.assertIn("B. c", arc["prompt"])
        self.assertEqual(
            question(
                "winogrande",
                {"sentence": "A _", "option1": "x", "option2": "y", "answer": "2"},
            )["gold"],
            "B",
        )
        with self.assertRaises(ValueError):
            question(
                "formal_logic", {"question": "?", "choices": ["t", "f"], "answer": -1}
            )

    def test_no_choice_fallback(self):
        a = evaluate([self.case], [self.bad], None)[0]
        self.assertTrue(a["invalid"])
        self.assertFalse(a["correct"])
        self.assertEqual(a["margin"], -2)
        for response in ["A or B", "", "D", "AB"]:
            self.assertTrue(
                evaluate([self.case], [dict(self.good, text=response)], None)[0][
                    "invalid"
                ]
            )

    def test_aliases(self):
        case = dict(self.case, kind="trivia", gold=["the U.S.A.", "United States"])
        for text, result in [
            ("United States.", True),
            ("U.S.A.", True),
            ("States", False),
            ("the", False),
        ]:
            self.assertEqual(
                evaluate([case], [dict(self.good, text=text)], None)[0]["correct"],
                result,
            )

    def test_same_total_can_hide_losses(self):
        cases = [self.case, dict(self.case, id="arc/2")]
        a = evaluate(cases, [self.good, self.bad], None)
        b = evaluate(cases, [self.bad, self.good], None)
        s = compare(cases, a, b)["public"]
        self.assertEqual(
            (s["prior"], s["correct"], s["lost"], s["gained"]),
            (1, 1, ["arc/1"], ["arc/2"]),
        )
        with self.assertRaises(ValueError):
            compare(cases, a, b[::-1])

    def test_rotation(self):
        base = evaluate([self.case], [self.good], None)
        c = dict(self.case, gold="C")
        for text, expected in [("B", (1, 0, 0)), ("C", (0, 1, 1)), ("To", (0, 0, 0))]:
            edited = evaluate([c], [dict(self.good, text=text)], None)
            s = rotations([self.case], base, [c], edited)
            self.assertEqual((s["same_letter"], s["same_choice"], s["both"]), expected)

    def test_pinned_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "arc.json").write_text(
                json.dumps(
                    {"data": {}, "sha256": "tampered", "revision": "", "url": ""}
                )
            )
            with self.assertRaises(ValueError):
                load_source(root, "arc")

    def test_suffix_scoring(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
        try:
            from public_suffix import grade
        finally:
            sys.path.pop(0)
        # Option B wins by the summed likelihood only in the plain context.
        frames = "0 0 0 -1\n0 0 1 -3\n0 1 0 -2\n0 1 1 -1\n1 0 0 -1\n1 0 1 -1\n1 1 0 -1\n1 1 1 -1"
        results = grade([self.case], [2, 2], frames)
        self.assertTrue(results["plain"][0]["correct"])
        self.assertIsNone(results["shared"][0]["winner"])
        with self.assertRaises(ValueError):
            grade([self.case], [2, 2], frames + "\n0 0 0 -1")
        with self.assertRaises(ValueError):
            grade([self.case], [2, 2], frames.replace("-3", "nan"))

    def test_native_capture(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = {"panel": "panel.json", "binary": "m.bin", "pieces": "m.txt"}
            (root / "panel.json").write_text("{}")
            (root / "m.txt").write_text("0 0 0 42\n1 0 0 42\n")
            raw = b"".join(
                struct.pack("<13f", mode, 0, 0, 33, 33, 4, *self.good["logits"], 0)
                for mode in [0, 1]
            )

            def record(blob):
                (root / "m.bin").write_bytes(blob)
                (root / "m.json").write_text(
                    json.dumps({k: sha(root / p) for k, p in files.items()})
                )

            record(raw)
            self.assertEqual(
                read_capture(root, "m", [self.case], hidden=1)["shared"][0]["text"], "B"
            )
            (root / "m.txt").write_text("")
            with self.assertRaisesRegex(ValueError, "mismatched"):
                read_capture(root, "m", [self.case], hidden=1)
            (root / "m.txt").write_text("0 0 0 42\n1 0 0 42\n")
            for blob in (raw[:-1], raw + raw, raw[52:] + raw[:52]):
                record(blob)
                with self.assertRaises(ValueError):
                    read_capture(root, "m", [self.case], hidden=1)


if __name__ == "__main__":
    unittest.main()
