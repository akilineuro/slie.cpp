import unittest
from slie_cpp.divergence_replay import first_divergence


class DivergenceReplayTest(unittest.TestCase):
    def test_find_earliest(self):
        self.assertEqual(first_divergence([3,2,6],[3,4,7]),1)
        self.assertEqual(first_divergence((0,4),(2,4)),0)
        self.assertEqual(first_divergence([4,5,6],[4,5,0]),2)

    def test_truncation(self):
        self.assertEqual(first_divergence([3,5],[]),0)
        self.assertEqual(first_divergence([3,5],[3]),1)

    def test_no_protectable_divergence(self):
        self.assertIsNone(first_divergence([0],[0]))
        self.assertIsNone(first_divergence([0],[0,2]))

    def test_reject_invalid_tokens_even_after_mismatch(self):
        for bad in (None,"x",[-1],[True],[0.0],[2**32],[1,False],[[1]],[0]*65537):
            with self.subTest(kind=type(bad)):
                with self.assertRaises(ValueError):
                    first_divergence(bad,[0])
                with self.assertRaises(ValueError):
                    first_divergence([0],bad)
        with self.assertRaises(ValueError):
            first_divergence([],[])
