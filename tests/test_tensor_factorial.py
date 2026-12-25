import unittest
from itertools import product

from slie_cpp.evaluation.interference import (
    margin_effect,
    paired_effect,
    projection_pair,
)

from experiments.tensor_report import DESIGN, loss_summary, swaps, validate


class TensorSwaps(unittest.TestCase):
    def test_validate_trace(self):
        groups = {
            "repair": [True] * 8,
            "retention": [True] * 20,
            "held_out": [True] * 12,
        }
        modes = ("plain", "header", "cached")
        design = {
            "targets": [(key, 1) for key, rows in groups.items() for _ in rows],
            "watch": [1, 2],
        }
        record = {
            "design": DESIGN,
            "planning": {
                "prompts": 32,
                "decisions": 92,
                "selected": 8,
                "first": 0,
                "later": 0,
                "selected_divergences": 0,
                "unselected_divergences": 0,
                "additional_forced_differences": 0,
                "passed": True,
            },
            "scores": {
                metric: {"plain": groups, "catalog": groups}
                for metric in ("first", "complete")
            },
            "tokens": {mode: [[1]] * 40 for mode in modes},
            "logits": {mode: [[1.0, 0.0]] * 40 for mode in modes},
        }
        validate(record, design)
        for field, mode, bad in [
            ("logits", "cached", [2.0, 1.0]),
            ("tokens", "cached", [1, 3]),
            ("logits", "plain", [0.0, 1.0]),
            ("logits", "plain", [float("nan"), 1.0]),
            ("tokens", "plain", [3]),
            ("logits", "plain", [1.0]),
        ]:
            before = record[field][mode][0]
            record[field][mode][0] = bad
            with self.assertRaises(ValueError):
                validate(record, design)
            record[field][mode][0] = before

    def test_roles(self):
        candidates = {"left": "ffn", "right": "attn", "third": "attn"}
        self.assertEqual(
            projection_pair(candidates, ["left", "right"]),
            {"attn": "right", "ffn": "left"},
        )
        for mask in (
            [],
            ["left"],
            ["left", "right", "third"],
            ["left", "other"],
            ["left", "left"],
        ):
            with self.assertRaises(ValueError):
                projection_pair(candidates, mask)

    def test_two_component_outcomes(self):
        for start, first, second, both in product((True, False), repeat=4):
            result = paired_effect(start, first, second, both)
            if start == both:
                self.assertEqual(
                    result, "unchanged" if first == second == start else "cancelled"
                )
            elif first == second:
                self.assertEqual(result, "either" if first == both else "combined")
            else:
                self.assertEqual(result, "first" if first == both else "second")
        with self.assertRaises(ValueError):
            paired_effect(1, True, False, False)

    def test_joint_flip_does_not_require_nonlinearity(self):
        self.assertEqual(paired_effect(True, True, True, False), "combined")
        self.assertEqual(margin_effect(3, 1, 1, -1)["interaction"], 0)
        effect = margin_effect(3, 2, 2, -1)
        self.assertEqual(effect["additive"], 1)
        self.assertEqual(effect["interaction"], -2)
        for value in (True, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                margin_effect(1, 2, 3, value)

    def test_single_fixed_rival_across_four_cells(self):
        def cell(winner, values):
            panel = {"repair": [winner == 1], "retention": [], "held_out": []}
            return {
                "scores": {"complete": {"plain": panel, "catalog": panel}},
                "tokens": {"plain": [[winner]], "cached": [[winner]]},
                "logits": {"plain": [values], "cached": [values]},
            }

        grid = {
            ("r", "r"): cell(1, [4, 0, 1]),
            ("p", "r"): cell(2, [3, 4, 0]),
            ("r", "p"): cell(1, [3, 0, 2]),
            ("p", "p"): cell(3, [2, 0, 3]),
        }
        design = {"targets": [["repair", 1]], "watch": [1, 2, 3]}
        a, b = swaps(grid, "r", "p", design)
        self.assertEqual(a["effect"], "attn")
        self.assertEqual(b["context"], "catalog")
        self.assertEqual(a["margin"], margin_effect(3, 3, 1, -1))
        summary = loss_summary([a, b])
        self.assertEqual(summary["effects"], {"attn": 2})
        self.assertEqual(summary["interaction_needed_for_strict_flip"], 2)
        design["watch"] = [1, 2]
        with self.assertRaises(ValueError):
            swaps(grid, "r", "p", design)
