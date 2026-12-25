import unittest
from copy import deepcopy

from slie_cpp.evaluation.assignment import compare_pair


def traces(costs, winners=(8,8)):
    return [[(t,w,c),(7,7,.25)] for t,w,c in
            zip((1,2,2,1),[winners[0]]*2+[winners[1]]*2,costs,strict=True)]


class Assignment(unittest.TestCase):
    def setUp(self):
        self.parent = traces([5,5,5,5])

    def test_uniform_likelihood_gain_has_no_separation(self):
        result = compare_pair(self.parent,traces([2,2,2,2]))["complete"]
        self.assertEqual(result["common_gain"],3)
        self.assertEqual(result["shifts"],[0,0])
        self.assertFalse(result["both_improved"])

    def test_shared_label_bias_and_partial_gain(self):
        result = compare_pair(self.parent,traces([2,4,4,2]))["opening"]
        self.assertEqual(result["candidate"]["bias"],2)
        self.assertEqual(result["candidate"]["separation"],0)
        self.assertFalse(result["both_improved"])
        result = compare_pair(traces([5,8,5,5]),traces([5,7,4,7]))["complete"]
        self.assertTrue(result["candidate"]["preferred"])
        self.assertFalse(result["both_improved"])

    def test_each_gap_must_be_positive_and_improve(self):
        result = compare_pair(traces([6,5,6,5]),traces([5,5,5,5]))["complete"]
        self.assertEqual(result["shifts"],[1,1])
        self.assertFalse(result["both_improved"])
        result = compare_pair(self.parent,traces([2,5,3,4]))["complete"]
        self.assertEqual(result["candidate"]["separation"],2)
        self.assertTrue(result["both_improved"])
        self.assertFalse(result["both_exact"])

    def test_endings_and_exact_generation_are_independent(self):
        edited = traces([.1,2,.1,2],(1,2))
        edited[0][1] = (7,4,4.)
        result = compare_pair(self.parent,edited)
        self.assertTrue(result["opening"]["both_exact"])
        self.assertFalse(result["complete"]["both_exact"])
        self.assertFalse(result["complete"]["both_improved"])

    def test_common_prefix_and_different_lengths(self):
        z = [[(0,0,.1)]+r for r in self.parent]
        self.assertEqual(compare_pair(z,z)["opening"]["shifts"],[0,0])
        z[1][0] = (0,1,.1)
        with self.assertRaises(ValueError):
            compare_pair(z,z)
        for changes in ((1,1,.1),(2,7,float("nan")),(2,8,-1)):
            invalid = deepcopy(self.parent)
            invalid[1][0] = changes
            with self.assertRaises(ValueError):
                compare_pair(self.parent,invalid)
        with self.assertRaises(ValueError):
            compare_pair(self.parent,self.parent[:3])
        bad = deepcopy(self.parent)
        bad[0].pop()
        with self.assertRaises(ValueError):
            compare_pair(self.parent,bad)
