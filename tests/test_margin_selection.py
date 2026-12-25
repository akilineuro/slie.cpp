import unittest
from slie_cpp.margin_selection import verify_search


class MarginSearch(unittest.TestCase):
    def test_full_or_prefix(self):
        grid = [25,50,75]
        rows = [(25,[.3,-.1]),(50,[.1,.4]),(75,[-.2,.4])]
        choice = verify_search(grid,.1,2,iter(rows))
        self.assertEqual(choice.per_mille,50)
        self.assertEqual(choice.previous,-.1)
        self.assertEqual(choice,verify_search(grid,.1,2,rows[:2]))
        self.assertIsNone(verify_search(grid,.5,2,rows))
        self.assertIsNone(verify_search(grid[:1],.1,2,rows[:1]))

    def test_incomplete_or_malformed(self):
        for data in ([],[(25,[0])],[(50,[.2])],[(25,[.2]),(50,[.3])],
                     [(25,[.2]),(50,[.1]),(75,[float("nan")])],
                     [(25,[True])],[(25,[.1,.2])],[(25,[.3]),(25,[.3])]):
            with self.assertRaises(ValueError):
                verify_search([25,50,75],.1,1,data)

    def test_plan(self):
        for grid in ([25,25],[50,25],[],[True],[1001],[0]):
            with self.assertRaises(ValueError):
                verify_search(grid,.1,1,[(25,[1])])
