import unittest

from experiments import prompt_interface, skill_sequence as seq


class Protocol(unittest.TestCase):
    def test_panels(self):
        cases = seq.examples()
        self.assertEqual(tuple(cases), seq.GROUPS)
        self.assertEqual([len(items) for items in cases.values()], [8, 8, 8, 8, 12])
        prompts = [p for group in cases.values() for p, _ in group]
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertFalse(set(prompts).intersection(q for q, _ in prompt_interface.cases()))
        for group in ("B_train", "B_transfer"):
            self.assertEqual([v for _, v in cases[group]], [" True", " False"] * 4)

    def test_stop_when_one_context_fails(self):
        spec = {"rows": [dict(group=g) for g in seq.GROUPS for _ in range(2)]}
        data = dict(plain=[False, True]*5, cached=[False, True]*5)
        self.assertEqual(seq.feasible(seq.summary(spec, data, data)), [])
        after = dict(plain=list(data["plain"]), cached=list(data["cached"]))
        after["cached"][1] = False
        after["plain"][6] = True
        stats = seq.summary(spec, data, after)
        self.assertEqual(stats["cached"]["A_train"]["losses"], [1])
        self.assertEqual(stats["plain"]["B_transfer"]["gains"], [6])
        self.assertEqual(len(seq.feasible(stats)), 2)

    def test_exact_complete_response(self):
        rows = [([(1, answer.encode().hex())], "stop") for _, answer in prompt_interface.cases()]
        self.assertTrue(all(prompt_interface.grade(rows)))
        rows[0][0].append((2, b" False".hex()))
        rows[1] = (rows[1][0], "length")
        self.assertEqual(prompt_interface.grade(rows)[:2], [False, False])
        with self.assertRaises(ValueError):
            prompt_interface.grade(rows[:-1])
