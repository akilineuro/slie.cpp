import unittest
from unittest.mock import patch

from slie_cpp.response_margins import requested_positions, summarize
from slie_cpp.shared_checks import preview


class Diagnostics(unittest.TestCase):
    def test_first_failure_and_teacher_forcing(self):
        opening = [(1, 4, 1.0, -1.0), (2, 2, 0.0, 3.0), (3, 3, 0.0, 4.0)]
        middle = [(1, 1, 0.0, 1.0), (2, 7, 1.0, -1.0), (3, 8, 1.0, -2.0)]
        stop = [(1, 1, 0.0, 2.0), (2, 2, 0.0, 1.0), (3, 8, 1.0, -1.0)]
        complete = [(1, 1, 0.0, 1.0), (2, 2, 0.0, 2.0), (3, 3, 0.0, 2.0)]
        stats = summarize(
            [opening, middle, stop, complete],
            [False, False, False, True],
            {(0, 0), (0, 1), (2, 0)},
            {3},
        )
        self.assertEqual(stats["plain"]["responses"]["opening"], 1)
        self.assertEqual(stats["plain"]["responses"]["continuation"], 1)
        self.assertEqual(stats["plain"]["requested"], 2)
        self.assertEqual(stats["plain"]["met_lead"], 1)
        self.assertEqual(stats["plain"]["reached"], 1)
        self.assertEqual(stats["plain"]["reached_met_lead"], 0)
        self.assertEqual(stats["prefixed"]["reached_met_lead"], 1)
        self.assertEqual(stats["prefixed"]["responses"]["complete"], 1)
        self.assertEqual(stats["prefixed"]["responses"]["stop"], 1)

    def test_bind_by_full_prefix_and_target(self):
        seq = [([1], [2, 3]), ([4, 1], [2, 3])]
        self.assertEqual(requested_positions(seq, {((1, 2), 3), ((4, 1), 7)}), {(0, 1)})

    @patch("slie_cpp.shared_checks.pieces", return_value={3: (False, b"word\n")})
    @patch(
        "slie_cpp.shared_checks.greedy_lines",
        return_value=[{"ids": (2, 7), "stopped": True}] * 2,
    )
    @patch(
        "slie_cpp.shared_checks.scores",
        return_value=[[(2, 2, 0.0, 2.0), (3, 7, 1.0, -1.0)]] * 2,
    )
    def test_combined_last_piece_is_content(self, score, lines, pieces):
        result = preview(
            None,
            None,
            "blk.1.attn_v.weight",
            (1.0,),
            [([1], [2, 3]), ([5], [2, 3])],
            3,
            lambda: None,
            repairs={((1,), 2)},
        )
        self.assertEqual(score.call_count, 6)
        for arm in result["margins"]["arms"].values():
            for schedule in ("serial", "batched"):
                self.assertEqual(arm[schedule]["plain"]["responses"]["continuation"], 1)
                self.assertIsNone(arm[schedule]["prefixed"]["mean_margin"])
