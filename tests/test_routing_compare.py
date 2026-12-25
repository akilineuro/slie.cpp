"""The matched comparison must detect constant-label shortcuts."""

import unittest

from experiments.routing_compare import routes
from experiments.routing_restart import transfer


class RoutingComparison(unittest.TestCase):
    def setUp(self):
        self.labels = [" True", " False"] * 4

    def test_contract_holds_across_templates(self):
        a = routes(["river", "island"])
        b = routes(["canal", "tunnel"], True)
        self.assertEqual([k for p, k in a + b], self.labels)
        self.assertEqual(len({p for p, k in a + b}), 8)
        for prompt, key in a + b:
            self.assertEqual(key == " True", "pine" in prompt)
            self.assertEqual(key == " False", "clay" in prompt)

    def test_constant_boolean_cannot_pass(self):
        cases = [(False, label == " True") for label in self.labels]
        report = transfer(cases, self.labels)
        for group in report.values():
            self.assertEqual(group, {"True": 2, "False": 0})

    def test_missing_template_or_label_fails(self):
        cases = [(False, True)] * 8
        with self.assertRaises(ValueError):
            transfer(cases[:-1], self.labels[:-1])
        with self.assertRaises(ValueError):
            transfer(cases, [" True"] * 8)
        self.assertEqual(
            transfer(cases, self.labels)["wording"], {"True": 2, "False": 2}
        )
