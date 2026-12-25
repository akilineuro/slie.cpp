import unittest
from unittest.mock import patch

from slie_cpp.projection_planning import screen_direction
from slie_cpp.sensitivity import signed_response

TENSOR = "blk.0.attn_v.weight"


class Sensitivity(unittest.TestCase):
    def test_both_signs(self):
        self.assertTrue(signed_response([1], [2], [0])["supported"])
        for negative in (1, 2):
            self.assertFalse(signed_response([1], [2], [negative])["supported"])
        for values in (([], [], []), ([0], [1], []), ([0], [float("inf")], [-1])):
            with self.assertRaises(ValueError):
                signed_response(*values)

    @patch("slie_cpp.sensitivity.scores")
    def test_native_override(self, score):
        def records(margin):
            return [[(1, 0, 2.0, -1 + margin)], [(2, 0, 2.0 + margin, -1)]]

        for reverse, expected in ((-0.1, TENSOR), (0.1, None)):
            score.reset_mock()
            score.side_effect = [records(0), records(0.1), records(reverse)] * 2
            report = screen_direction(None, None, TENSOR, [1.0], [([5], 1, 2)], q8=True)
            self.assertEqual(report["projection"], expected)
            calls = score.call_args_list
            self.assertEqual(len(calls), 6 if expected else 3)
            for i, c in enumerate(calls):
                self.assertEqual(c.kwargs["serial"], i < 3)
                self.assertTrue(c.kwargs["margins"] and c.kwargs["q8"])
            self.assertEqual(
                [c.kwargs["preview"].splitlines()[-1] for c in calls[:3]],
                [TENSOR + " 0", "0 1065353216", "0 3212836864"],
            )

    @patch("slie_cpp.sensitivity.scores")
    def test_pair_improvement_hides_worsening_winner(self, score):
        def records(pair, gap):
            return [[(1, 0, 3.0, gap)], [(2, 0, 3.0 + pair, gap - pair)]]

        stable = [records(0, -1), records(0.1, -0.9), records(-0.1, -1.1)]
        for serial_ok in (False, True):
            for plus, minus in ((-1.2, -0.8), (-0.9, -0.8), (-1, -1.1), (0, -1.1)):
                score.side_effect = (stable if serial_ok else []) + [
                    records(0, -1),
                    records(0.1, plus),
                    records(-0.1, minus),
                ]
                report = screen_direction(
                    None, None, TENSOR, [1.0], [([5], 1, 2)], q8=True
                )
                self.assertIsNone(report["projection"])
                self.assertEqual(report["reason"], "unstable_native_response")
                veto = report["batch" if serial_ok else "native"]
                self.assertTrue(veto["pair_supported"])
                self.assertFalse(veto["supported"])

    @patch("slie_cpp.sensitivity.scores")
    def test_inconsistent_winners(self, score):
        score.return_value = [[(1, 0, 2.0)], [(2, 3, 1.0)]]
        with self.assertRaisesRegex(ValueError, "winner drift"):
            screen_direction(None, None, TENSOR, [1.0], [([5], 1, 2)], q8=False)


class Planner(unittest.TestCase):
    def test_no_second_choice_after_confirmation_failure(self):
        try:
            import mlx.core  # noqa: F401
        except ImportError:
            self.skipTest("needs MLX")
        from slie_cpp.projection_planning import plan_projection

        first = {"prompts": [[0]]}
        second = {"prompts": [[1]]}
        with (
            patch("slie_cpp.Engine"),
            patch(
                "slie_cpp.projection_planning.eligible_projections",
                return_value={"k": 1, "j": 2},
            ),
            patch("slie_cpp.internal_debug.load_decoder", return_value=(None, None)),
            patch(
                "slie_cpp.common_direction.diagnose",
                side_effect=[{"ranked": ["k", "j"]}, {"supported": False}],
            ) as check,
            patch("slie_cpp.projection_planning.screen_direction") as screen,
        ):
            with self.assertRaisesRegex(ValueError, "overlapping"):
                plan_projection(None, None, None, 2, first, first)
            report = plan_projection(None, None, None, 2, first, second)
            self.assertIsNone(report["projection"])
            self.assertEqual(check.call_args.args[1], ["k"])
            screen.assert_not_called()
