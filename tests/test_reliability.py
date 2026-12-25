"""Offline checks for option order, scoring and calibration separation."""

import unittest

from slie_cpp.evaluation.reliability import (
    Separation,
    order_result,
    rotations,
    written_result,
)


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.cases = list(
            rotations("arc", "arc/55", "Pick.", ["red", "blue", "pink"], 1)
        )

    def result(self, letters):
        answers = [{"text": l, "logits": [6.0, 2.0, 1.0]} for l in letters]
        return order_result(list(zip(self.cases, answers, strict=True)))

    def test_constant_letter(self):
        report = self.result("AAA")
        self.assertTrue(report["same_letter"])
        self.assertFalse(report["stable_choice"])
        self.assertEqual(report["correct"], 1)
        self.assertTrue(report["tie"])
        self.assertFalse(report["balanced_correct"])
        self.assertEqual(self.result(["", "To", "A"])["invalid"], 2)

    def test_constant_content(self):
        report = self.result("BAC")
        self.assertTrue(report["all_correct"])
        self.assertTrue(report["stable_choice"])
        self.assertFalse(report["same_letter"])
        answers = [
            {"text": "A", "logits": scores}
            for scores in ([6, 3, 1], [7, 2, 1], [6, 2, 2])
        ]
        report = order_result(list(zip(self.cases, answers, strict=True)))
        self.assertTrue(report["balanced_correct"])
        self.assertEqual(report["correct"], 1)
        self.assertFalse(report["all_correct"])

    def test_invalid_orders(self):
        self.cases[1]["gold"] = "C"
        with self.assertRaises(ValueError):
            self.result("AAA")
        with self.assertRaises(ValueError):
            list(rotations("arc", "arc/1", "Q", ["x", " X "], 0))
        with self.assertRaises(ValueError):
            order_result([(self.cases[0], {})])

    def test_separation(self):
        seen = Separation(["Old prompt"], [[1, 2]])
        for prompt, ids in [("OLD  prompt", [1]), ("ok", [1, 2])]:
            with self.assertRaises(ValueError):
                seen.check({"id": "new", "prompt": prompt}, ids)
        seen.check({"id": "new", "prompt": "safe"}, [1])
        with self.assertRaises(ValueError):
            seen.check({"id": "new", "prompt": "other"}, [3])

    def test_subject_restatement(self):
        c = {
            "field": "written",
            "gold": "rome",
            "prompt": "What is the capital of Italy?",
        }
        self.assertTrue(
            written_result(c, "The capital of Italy is Rome.", False)["content"]
        )
        self.assertFalse(
            written_result(c, "The capital of Spain is Rome.", False)["content"]
        )
        self.assertFalse(
            written_result(c, "The capital of Italy is not Rome.", False)["content"]
        )
        self.assertFalse(
            written_result({"field": "code", "gold": "O"}, "o", False)["content"]
        )

    def test_no_substring_credit(self):
        c = {"field": "language", "gold": "dog"}
        r = written_result(c, "The answer is a dog.", False)
        self.assertTrue(r["content"])
        self.assertFalse(r["strict"])
        for text in ["not dog", "dog or cat", "dogma", "dog is wrong"]:
            self.assertFalse(written_result(c, text, False)["content"])


if __name__ == "__main__":
    unittest.main()
