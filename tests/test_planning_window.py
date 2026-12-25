import time
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from slie_cpp.planning_guards import PlanningBank


class Window(unittest.TestCase):
    def setUp(self):
        self.bank = PlanningBank(
            "public",
            "parent",
            "profile",
            ((1,), (2,), (3,), (4,)),
            2,
            time.time() + 60,
            True,
            3,
            True,
        )
        self.auth = Mock()
        for name in ("scores", "pieces"):
            p = patch("slie_cpp.planning_guards." + name)
            setattr(self, name, p.start())
            self.addCleanup(p.stop)
        self.pieces.return_value = {
            5: (False, b"a"),
            6: (False, b"\n\n"),
            7: (True, b""),
            8: (False, b"b"),
        }
        self.verified = [
            [(5, 5, 0.3), (8, 8, 0.7), (6, 6, 0.5)],
            [(6, 6, 0.4)],
            [(7, 7, 0.6)],
            [(8, 8, 0.3), (6, 6, 0.6)],
        ]
        self.scores.side_effect = [
            [[(0, i, 1)] for i in (5, 6, 7, 8)],
            [[(0, i, 1)] for i in (8, 6)],
            [[(0, 6, 1)]],
            self.verified,
        ]

    def decisions(self, bank=None, reserved=()):
        return (bank or self.bank).decisions(
            "model", "build", self.auth, reserved=reserved
        )

    def test_parent_only_fixed_budget_and_ties(self):
        self.assertEqual(
            self.decisions(),
            [
                {"x": [1, 5], "target": 8, "repair": False, "guard": "profile"},
                {"x": [3], "target": 7, "repair": False, "guard": "profile"},
            ],
        )
        self.assertEqual(
            self.scores.call_args_list[1].args[1], [([1, 5], [0]), ([4, 8], [0])]
        )
        self.assertEqual(
            self.scores.call_args.args[1],
            [([1], [5, 8, 6]), ([2], [6]), ([3], [7]), ([4], [8, 6])],
        )

    def test_separate_authority(self):
        with self.assertRaises(PermissionError):
            replace(self.bank, continuation_consent=False)
        for opts in ({"expires": 0}, {"consent": False}):
            with self.assertRaises(PermissionError):
                self.decisions(replace(self.bank, **opts))
        self.scores.assert_not_called()

    def test_limits(self):
        for opts in (
            {"max_tokens": True},
            {"max_tokens": 9},
            {"max_tokens": 0},
            {"prefixes": ((1,) * 4095, (2,))},
            {"prefixes": tuple((i,) * 1000 for i in range(30))},
        ):
            with self.assertRaises(ValueError):
                replace(self.bank, **opts)

    def test_no_unreviewed_nested_inputs(self):
        for reserved in (None, ((1,),), ((4, 8, 6),), ((3, 7, 1),)):
            with self.assertRaises(PermissionError):
                self.decisions(reserved=reserved)
        with self.assertRaises(PermissionError):
            self.decisions(replace(self.bank, prefixes=((1,), (1, 5))))
        with self.assertRaises(PermissionError):
            self.decisions(
                replace(self.bank, prefixes=((1, 2), (1, 5))), reserved=((1,),)
            )
        self.scores.assert_not_called()

    def test_revoke_between_rounds(self):
        self.auth.side_effect = [None, None, PermissionError("expired")]
        with self.assertRaisesRegex(PermissionError, "expired"):
            self.decisions()
        self.scores.assert_called_once()
        self.pieces.assert_called_once()

    def test_bad_unselected_winner_rejected(self):
        self.verified[3][-1] = (6, 7, 0.1)
        with self.assertRaisesRegex(ValueError, "unstable"):
            self.decisions()

    def test_truncated_replay_rejected(self):
        self.verified[0].pop()
        with self.assertRaises(ValueError):
            self.decisions()

    def test_empty_piece_rejected(self):
        self.pieces.return_value[5] = (False, b"")
        with self.assertRaisesRegex(ValueError, "empty"):
            self.decisions()

    def prepare(self):
        plan = self.bank.prepare("model", "build", self.auth, reserved=())
        self.scores.side_effect = None
        self.scores.return_value = self.verified
        return plan

    def test_first_divergence_only(self):
        plan = self.prepare()
        self.verified[0] = [(5, 6, 0.1), (8, 6, 0.1), (6, 5, 0.1)]
        self.verified[3][-1] = (6, 5, 0.1)
        result = plan._compare(self.verified, set())
        self.assertEqual(result["first"], 1)
        self.assertEqual(result["later"], 1)
        self.assertEqual(result["additional_forced_differences"], 2)
        self.assertEqual(result["selected_divergences"], 0)
        self.assertFalse(result["passed"])
        self.assertEqual(len(plan.rows()), 2)

    def test_equal_ids_changed_pieces_and_stop(self):
        plan = self.prepare()
        before = self.pieces.return_value
        self.pieces.side_effect = [
            before,
            {**before, 7: (False, b""), 6: (False, b"z")},
        ]
        with patch("slie_cpp.planning_guards.sha", side_effect=["parent", "next"] * 2):
            r = plan.review("a", "b", "next", "build", self.auth)
        self.assertEqual((r["first"], r["later"]), (2, 2))
        self.assertFalse(r["passed"])

    def test_reject_incomplete_or_invalid_replay(self):
        plan = self.prepare()
        for row in ([], [(6, 1, float("nan"))], [(8, 8, 0.3)], [(6, -1, 1)]):
            self.verified[1] = row
            with self.assertRaises(ValueError):
                plan._compare(self.verified, set())

    def test_reject_changed_candidate(self):
        plan = self.prepare()
        with (
            patch(
                "slie_cpp.planning_guards.sha",
                side_effect=["parent", "next", "parent", "changed"],
            ),
            self.assertRaises(PermissionError),
        ):
            plan.review("a", "b", "next", "build", self.auth)

    def test_expired_plan_cannot_score(self):
        plan = self.prepare()
        self.scores.reset_mock()
        with (
            patch("slie_cpp.planning_guards.time.time", return_value=self.bank.expires),
            self.assertRaises(PermissionError),
        ):
            plan.review("a", "b", "next", "build", self.auth)
        self.scores.assert_not_called()
