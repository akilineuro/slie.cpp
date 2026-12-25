import unittest
from slie_cpp.warning_review import prioritize, Review


class ReviewTests(unittest.TestCase):
    def test_priority_and_pending(self):
        review = prioritize([2,1,3,0],[3,1,0],[0,3])
        self.assertEqual(review,Review((2,),(0,3),(1,)))
        self.assertEqual(review.priority,(2,0,3))

    def test_no_common_or_no_alert(self):
        self.assertEqual(prioritize([1],[],[]).priority,(1,))
        self.assertEqual(prioritize([1],[1],[]).pending,(1,))
        self.assertEqual(prioritize([],[],[]),Review((),(),()))

    def test_reject_inconsistent_cohorts(self):
        for args in (([1],[0],[]),([1],[],[1]),([1,1],[],[]),([1],[1],[True]),([-1],[],[])):
            with self.assertRaises(ValueError):
                prioritize(*args)
