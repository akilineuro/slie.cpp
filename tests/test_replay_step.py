import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("numpy"), "requires numerical extras")
class ReplayProjection(unittest.TestCase):
    def test_conflicts_hidden_in_mean(self):
        from slie_cpp.replay_step import project_step
        result, audit = project_step([1, -1, 2], [[1, 0, 0], [0, 1, 0]])
        self.assertEqual(list(result), [0, 0, 2])
        self.assertEqual(audit["residual"], 0)
        self.assertLess(audit["fraction"], 1)

    def test_redundant_and_inactive_constraints(self):
        from slie_cpp.replay_step import project_step
        result, _ = project_step([3, 1], [[1, 1], [-3, -3], [0, 0]])
        self.assertAlmostEqual(result[0], 1)
        self.assertAlmostEqual(result[1], -1)
        result, audit = project_step([1, 2], [[0, 0]])
        self.assertEqual(list(result), [1, 2])
        self.assertEqual(audit["constraints"], 0)

    def test_invalid(self):
        from slie_cpp.replay_step import project_step
        for guards in ([], [[0]], [[float("nan"), 1]], [[0, 0, 0]]):
            with self.assertRaises(ValueError):
                project_step([1, 2], guards)


@unittest.skipUnless(find_spec("aiohttp"), "requires evaluation extras")
class PairedPanel(unittest.TestCase):
    def test_same_input_opposite_answers_and_unseen_operands(self):
        from experiments.paired_skills import design
        panels, controls = design()
        prompts = controls + [p for rows in panels.values() for p, _ in rows]
        self.assertEqual(len(prompts), len(set(prompts)))
        for suffix in ("", "_new", "_wording"):
            for (p, a), (q, b) in zip(panels["A"+suffix], panels["B"+suffix], strict=True):
                self.assertEqual(p.replace("miv", "tor"), q)
                self.assertIn(b, q)
                self.assertNotEqual(a, b)
                self.assertEqual(a, b[::-1])
        seen = {v for key in ("A","B") for _,v in panels[key]}
        for key in ("A_new", "B_new"):
            self.assertTrue(seen.isdisjoint(v for _,v in panels[key]))
        # One composed operand reverses a training operand. Keep this
        # limitation visible in the frozen diagnostic instead of refitting.
        overlap = [i for i, (_,v) in enumerate(panels["combine"]) if v in seen]
        self.assertEqual(overlap, [6, 7])

    def test_separate_scores_can_hide_instruction_collapse(self):
        from experiments.paired_skills_review import pairs
        a = [[True, True, "12"], [False, False, "34"]]
        b = [[False, False, "12"], [True, True, "34"]]
        stats = pairs(a, b)
        self.assertEqual(stats["both"], [])
        self.assertEqual(stats["same_output"], [0, 1])
        self.assertEqual(stats["only_A"], [0])
        self.assertEqual(stats["only_B"], [1])
        with self.assertRaises(ValueError):
            pairs(a, b[:1])

    def test_independent_mirrored_operands(self):
        from experiments.paired_skills import design
        from experiments.paired_skills_order import cases
        panels, _ = design()
        rows = cases(panels)
        inputs = {x for _,x,_,_ in rows}
        self.assertEqual(len(rows), 2*len(inputs))
        self.assertTrue(inputs)
        self.assertEqual(inputs, {x[::-1] for x in inputs})
        self.assertTrue(inputs.isdisjoint(y for key, group in panels.items()
                                          if key != "retention" for _,y in group))

    def test_conditional_probe(self):
        from experiments.paired_skills_probe import diagnose
        result = diagnose([[(1,1,1),(2,1,3),(3,3,1)],[(2,1,2),(1,1,1),(3,3,1)]])
        self.assertEqual(result["margin"], -1)
        self.assertTrue(result["repeat_given_first"])
        self.assertFalse(result["second_given_first"])
