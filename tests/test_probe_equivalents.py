import unittest

from experiments.probe_equivalents import groups, matches
from experiments.probe_cost import choices, line_probe
from experiments.region_transfer import groups as earlier
from experiments.scoped_release import banks, FRESH, check


class EquivalentAnswers(unittest.TestCase):
    def test_verified_choices_and_fresh_prompts(self):
        known = {t.prompt for g in (earlier(),banks(),banks(FRESH)) for batch in g.values() for t in batch}
        fresh = [t for batch in groups().values() for t in batch]
        self.assertEqual(len({t.prompt for t in fresh}-known),45)
        for t in fresh:
            probe = line_probe(t)
            self.assertEqual(len(choices(t)),4 if t.target=="|" else 2)
            for answer in choices(t):
                self.assertTrue(check(t,answer[:-1].decode()))
                self.assertTrue(matches(probe,[(1,answer.hex(),None)]))
                self.assertFalse(matches(probe,[(1,(answer+b"x").hex(),None)]))
            other = next(u for u in fresh if u.left==t.left and u.right==t.right and u.target!=t.target)
            self.assertFalse(matches(probe,[(1,choices(other)[0].hex(),None)]))

    def test_incomplete_proof_is_not_success(self):
        task = groups()["original"][0]
        probe = line_probe(task)
        prefix = choices(task)[0][:-1].hex()
        with self.assertRaises(ValueError):
            matches(probe,[(1,prefix,None)])
        self.assertFalse(matches(probe,[(1,prefix,"stop")]))
