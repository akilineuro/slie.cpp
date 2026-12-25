"""Native confidence and behavior decision checks without MLX."""

import unittest
from pathlib import Path
from unittest.mock import patch

from slie_cpp.guard_audit import audit, compare, scores, verified_decisions


class GuardAudit(unittest.TestCase):
    @patch("slie_cpp.guard_audit.subprocess.check_output")
    def test_complete_sequence_including_stop(self, run):
        run.return_value = "header\n0 1 3 3 .1\n0 2 4 4 .1\n1 1 3 3 .2\n1 2 4 5 .3"
        selected = verified_decisions(
            "base", [([1], [3, 4]), ([2], [3, 4])], "behavior", Path("build")
        )
        self.assertEqual(
            selected,
            [
                (
                    0,
                    [
                        {"x": [1], "target": 3, "repair": False, "guard": "behavior"},
                        {
                            "x": [1, 3],
                            "target": 4,
                            "repair": False,
                            "guard": "behavior",
                        },
                    ],
                )
            ],
        )

    @patch("slie_cpp.guard_audit.subprocess.check_output")
    def test_bad_measurements(self, run):
        for row in (
            "",
            "0 1 3 3 nan",
            "0 1 3 3 -1",
            "0 2 3 3 .2",
            "1 1 3 3 .2",
            "0 1 4 3 .5",
        ):
            run.return_value = "header\n" + row
            with self.assertRaises(ValueError):
                scores("base", [([1], [3])], Path("build"))

    @patch("slie_cpp.guard_audit.scores")
    def test_both_schedules_can_veto(self, read):
        rows = [{"x": [i], "target": 8, "guard": "confidence"} for i in (1, 2)]

        def trace(a=8, b=8, cost=0.1):
            return [[(8, a, cost)], [(8, b, cost)]]

        for before, after, lost in (
            (trace(7), trace(8, 7), [0, 1]),
            (trace(), trace(cost=0.13), []),
            (trace(cost=0.13), trace(), []),
        ):
            read.side_effect = [trace(), before, trace(), after]
            vote = audit("base", "edit", rows, Path("build"))["confidence"]
            self.assertFalse(vote["passed"])
            self.assertEqual(vote["lost"], lost)
            self.assertTrue(read.call_args.kwargs["serial"])

    @patch("slie_cpp.guard_audit.scores")
    def test_guard_recheck_revoked(self, read):
        def authorize():
            if read.call_count == 2:
                raise PermissionError("revoked")

        read.return_value = [[(8, 8, 0.1)]]
        with self.assertRaisesRegex(PermissionError, "revoked"):
            audit(
                "base",
                "edit",
                [dict(x=[1], target=8, guard="confidence")],
                Path("build"),
                authorize=authorize,
            )
        self.assertEqual(read.call_count, 2)

    def test_increased_loss_without_flip(self):
        self.assertFalse(compare([[(8, 8, 0.10)]], [[(8, 8, 0.14)]])["passed"])


if __name__ == "__main__":
    unittest.main()
