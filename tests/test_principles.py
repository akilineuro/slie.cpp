"""Unit fixtures only. No test module is imported by the session driver."""

import unittest
from dataclasses import replace

from slie_cpp.principles import extract, generalize
from slie_cpp.session_learning import Experience
from slie_cpp.string_compat import request

from experiments.principle_session import composed


class PrincipleTests(unittest.TestCase):
    def setUp(self):
        self.row = Experience(
            request("removeprefix", "test").prompt,
            " text if not text.startswith(prefix) else text[len(prefix):]",
            True,
        )

    def test_role_abstraction(self):
        rows, rules = generalize((self.row,), "test", limit=2)
        self.assertEqual(len({r.prompt for r in rows}), 3)
        self.assertEqual(
            rules,
            [
                {
                    "condition": "arg0.startswith(arg1)",
                    "transform": "arg0[len(arg1):]",
                    "fallback": "arg0",
                }
            ],
        )
        self.assertNotIn("text", rows[1].answer)
        self.assertNotIn("not", rows[0].answer)
        with self.assertRaises(ValueError):
            generalize((self.row,), "test", limit=17)

    def test_refuse_untrusted_or_redundant(self):
        for row in (
            replace(self.row, repair=False),
            replace(self.row, prompt="# modified\n" + self.row.prompt),
            replace(
                self.row,
                answer="text if text.startswith(prefix) else text[len(prefix):]",
            ),
            replace(
                self.row, answer=f"text if len(text)<len(text) else ({self.row.answer})"
            ),
        ):
            self.assertIsNone(extract(row, "test"))

    def test_composition_requires_both_steps(self):
        task = composed("removeprefix", "upper")
        self.assertFalse(task.check(self.row.answer, "evaluation").passed)
        self.assertFalse(task.check("text.upper()", "evaluation").passed)
        self.assertTrue(task.check(f"({self.row.answer}).upper()", "evaluation").passed)
