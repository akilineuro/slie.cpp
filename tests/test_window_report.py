import unittest

from experiments.window_report import comparison


class Comparison(unittest.TestCase):
    def test_equal_totals_can_hide_lost_gains_and_new_losses(self):
        result = comparison(
            [True, True, False, False],
            [False, True, True, False],
            [True, False, False, True],
        )
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["kept_gains"], 0)
        for key in ("new_losses", "recovered", "lost_gains", "losses", "gains"):
            self.assertEqual(result[key], 1)

    def test_missing_and_invalid_outcomes(self):
        for row in ([False, True], [1], []):
            with self.assertRaises(ValueError):
                comparison([True], [False], row)


class Validation(unittest.TestCase):
    def test_disallow_disagreement_and_undercounted_cutoffs(self):
        from experiments.window_report import validate_calibration

        zero = {"plain": 0, "cached": 0, "header": 0}
        validate_calibration(zero, zero)
        for bad in (dict(zero, cached=1), dict(zero, plain=True), dict(zero, plain=33)):
            with self.assertRaises(ValueError):
                validate_calibration(bad, zero)
        with self.assertRaises(ValueError):
            validate_calibration(zero, dict(zero, plain=1))

    def test_forced_differences_need_a_prior_divergence(self):
        from experiments.window_report import validate_plan

        plan = {
            "prompts": 32,
            "decisions": 92,
            "selected": 8,
            "first": 0,
            "later": 0,
            "selected_divergences": 0,
            "unselected_divergences": 0,
            "additional_forced_differences": 0,
            "passed": True,
        }
        validate_plan(plan)
        for bad in (
            dict(plan, first=1),
            dict(plan, selected_divergences=1),
            dict(plan, additional_forced_differences=1),
            dict(plan, passed=1),
        ):
            with self.assertRaises(ValueError):
                validate_plan(bad)

    def test_check_both_contexts_and_all_cases(self):
        from experiments.window_report import validate_scores

        rows = {
            metric: {
                mode: {
                    k: [False] * n
                    for k, n in (("held_out", 12), ("repair", 8), ("retention", 20))
                }
                for mode in ("plain", "catalog")
            }
            for metric in ("first", "complete")
        }
        validate_scores(rows)
        rows["complete"]["catalog"]["held_out"][0] = True
        with self.assertRaises(ValueError):
            validate_scores(rows)
        rows["complete"]["catalog"]["held_out"].pop(0)
        with self.assertRaises(ValueError):
            validate_scores(rows)
