import unittest
from slie_cpp.edit_scope import compare_scope


def run(hits, changed):
    return {m: dict(correct=hits, changed=changed) for m in ("plain", "cached")}


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.base = run([True, False, False], [])
        self.full = run([True, True, False], [0, 1])

    def compare(self, part):
        return compare_scope(self.base, self.full, part, 3)

    def test_preserve_individual_gains(self):
        self.assertTrue(self.compare(run([True, True, False], [1]))["plain"]["dominates"])
        result = self.compare(run([True, False, True], []))["plain"]
        self.assertEqual(result["missing"], [1])
        self.assertEqual(result["additional"], [2])
        self.assertFalse(result["dominates"])

    def test_no_moved_drift_or_replay_loss(self):
        part = run([True, True, False], [2])
        part["cached"] = dict(correct=[False, True, True], changed=[])
        result = self.compare(part)
        self.assertEqual(result["plain"]["new_changes"], [2])
        self.assertEqual(result["cached"]["lost"], [0])
        self.assertFalse(any(r["dominates"] for r in result.values()))

    def test_invalid_or_empty_evidence(self):
        for hits, changes in (([True], []), ([True, 1, False], []),
                              ([True]*3, [1, 1]), ([True]*3, [3])):
            with self.assertRaises(ValueError):
                self.compare(run(hits, changes))
        self.full = run([True, False, False], [0])
        self.assertFalse(self.compare(self.base)["plain"]["dominates"])
