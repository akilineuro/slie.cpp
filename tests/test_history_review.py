import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.retention import compare_history


class HistoryReviewTests(unittest.TestCase):
    def test_disjoint_ancestor_gains(self):
        def version(*wins):
            return {i:"pass" if i in wins else "wrong" for i in range(6)}
        history = [(version(i),()) for i in range(4)]
        report = compare_history(iter(history),version(0,2,3,4))
        self.assertEqual(report.versions,4)
        self.assertEqual(report.primary_controls,4)
        self.assertEqual(report.primary_losses,(1,))
        self.assertEqual(report.recovered,(0,2))
        self.assertEqual(report.new_passes,(4,))
        self.assertFalse(report.passed)
        self.assertTrue(compare_history(history,version(0,1,2,3)).passed)

    def test_strongest_verifier(self):
        extra = {1:"unsupported",2:"unsupported"}
        first = {1:"pass",2:"wrong"}
        history = [(first,()),(extra,(1,2))]
        report = compare_history(history,extra,candidate_extra=(1,))
        self.assertEqual(report.primary_losses,(1,))
        self.assertEqual(report.supplemental_losses,(2,))
        self.assertFalse(report.passed)
        report = compare_history(history,{1:"pass",2:"pass"})
        self.assertTrue(report.passed)
        self.assertEqual(report.new_passes,())

    def test_bad_panel(self):
        candidate = {1:"pass"}
        for history in ([],[({1:"wrong"},())],[({True:"pass"},())],
                        [({1:"pass"},(1,))],[({2:"pass"},())],[({1:"unknown"},())],
                        [({1:"unsupported"},(1,1))],[(candidate,)]):
            with self.assertRaises(ValueError):
                compare_history(history,candidate)
