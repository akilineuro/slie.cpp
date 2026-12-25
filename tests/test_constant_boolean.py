import unittest
from types import SimpleNamespace

from slie_cpp.constant_boolean import BooleanVerdict, check
from slie_cpp.public_batch import _role
from slie_cpp.semantic_intake import classify


class ConstantBooleanTests(unittest.TestCase):
    def test_equivalence_in_preparation(self):
        task = SimpleNamespace(prompt="Synthetic constant expression")
        def role(value):
            return _role(lambda t, raw: check(True, raw), task, b" True\n", value)
        self.assertEqual(role(b" True\n"), "replay")
        self.assertEqual(role(b" {1,2} and {2} != {3}\n\n"), "equivalent")
        self.assertEqual(role(b" {1,2}.isdisjoint({2})\n"), "repair")
        self.assertEqual(role(b" not ({1,2} & {3})\n"), "equivalent")
        self.assertEqual(role(b" maybe()\n"), "unproven")

    def test_only_proved_boolean_disagreement_can_repair(self):
        self.assertIsNone(classify(check(False, b" {1,2} != {2,3}\n")))
        self.assertEqual(classify(check(False, b" {1} == {2}\n")), "equivalent")
        self.assertEqual(classify(BooleanVerdict(True, 0)), "unproven")
        self.assertIsNone(check(1, b"True\n"))
        self.assertIsNone(check(True, b"True\xff\n"))

    def test_unsupported_operands_and_incomplete_lines(self):
        for raw in (b"True", b"True\nextra", b"1\n", b"{1} and {2}\n",
                    b"False and unknown()\n", b"True or obj.attr\n",
                    b"{1}.isdisjoint(xs)\n", b"1/0\n", b"set()\n",
                    b"{1} == {2} == {3}\n", b"{1}.discard(1)\n",
                    b"not "*20 + b"False\n", b" "*512+b"True\n"):
            with self.subTest(raw=raw):
                self.assertEqual(classify(check(True, raw)), "unproven")

    def test_altered_answer_key_is_not_a_counterexample(self):
        task = SimpleNamespace(prompt="Synthetic constant expression")
        def inconsistent(_, value):
            return check(value == b" True\n", value)
        self.assertEqual(_role(inconsistent, task, b" True\n", b" not False\n"), "unproven")

    def test_integer_counterexample_also_requires_a_stable_key(self):
        from slie_cpp.semantic_intake import IntegerVerdict
        task = SimpleNamespace(prompt="Synthetic integer expression")
        def role(expected):
            def checker(_, value):
                return IntegerVerdict(2 if value == b"2\n" else expected, int(value))
            return _role(checker, task, b"2\n", b"1\n")
        self.assertEqual(role(3), "unproven")
        self.assertEqual(role(2), "repair")
