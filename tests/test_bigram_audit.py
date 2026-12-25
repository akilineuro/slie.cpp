import unittest

from experiments.bigram_audit import choose
from slie_cpp.guard_coverage import diverse_strata


class BigramCoverage(unittest.TestCase):
    def test_prefers_new_pairs_under_same_length(self):
        prefixes = [[1,2,3],[4,5,6],[1,2,4],[6,7,8],[3,4,5,6]]
        self.assertEqual(diverse_strata(prefixes,[2,1,4,2,3],2),[0,3])
        self.assertEqual(diverse_strata(prefixes,[2,1,4,2,5],2),[0,4])

    def test_tie_order_and_bad_prefixes(self):
        self.assertEqual(diverse_strata([[1,2],[3,4]],[1,1],1),[0])
        for xs in ([[True]],[[2**32]],[[-1]],[[]],[[1],[2]]):
            with self.assertRaises(ValueError):
                diverse_strata(xs,[1],1)

    def test_disjoint_reserve_and_parent_correct_only(self):
        records = []
        traces = []
        for mode in ("plain","header"):
            for i in range(7):
                records.append(dict(mode=mode,group="reserve" if i==6 else "probe",
                                    x=[len(records),4],y=[1,2,3]))
                traces.append([(1,1,.1),(2,2,.1),(3,5 if i==0 else 3,i)])
        arms = choose(records,traces)
        for selected in arms.values():
            self.assertEqual(len(set(selected)),8)
            self.assertFalse(set(selected) & {0,6,7,13})
        traces[6][1] = (2,3,70.)
        self.assertEqual(arms,choose(records,traces))
        traces[1][0] = (1,4,2.)
        traces[2][0] = (1,4,2.)
        with self.assertRaises(ValueError):
            choose(records,traces)
