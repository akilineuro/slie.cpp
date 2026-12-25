import unittest
from experiments.guard_comparison import examples
from experiments.guard_comparison_review import match


class GuardComparison(unittest.TestCase):
    def test_fresh_splits(self):
        train, unseen, planning, retention = examples()
        prompts = [x for x,_ in train+unseen] + [x for _,x,_ in planning+retention]
        self.assertEqual(len(prompts),len(set(prompts)))
        self.assertEqual([y for x,y in unseen],[y for x,y in train]*2)
        self.assertEqual(len(set(y for x,y in train)),2)

    def setUp(self):
        self.roots = {"plain":(1,), "cached":(7,1)}
        self.expected = dict.fromkeys(self.roots,b"42")
        self.pieces = {2:(False,b"4"), 3:(False,b"2"), 4:(False,b"\n")}
        self.rows = [dict(x=list(x + (2,3)[:j]),target=t,guard="profile")
                     for x in self.roots.values() for j,t in enumerate((2,3,4))]
        self.risk = [self.rows[1],self.rows[5]]

    def compare(self, a, b):
        return match(a, b, self.roots, self.expected, self.pieces)

    def test_same_subject_and_position(self):
        self.assertEqual(self.compare(self.risk,self.rows), [(0,1),(1,5)])
        for bad in (self.risk[:1],self.risk*2,[dict(self.risk[0],target=3+1),self.risk[1]]):
            with self.assertRaises(ValueError):
                self.compare(bad,self.rows)

    def test_complete_coverage(self):
        for bad in (self.rows[1:],self.rows[:-1],self.rows[:3]+self.rows[:3],
                    [dict(self.rows[0], target=3)]+self.rows[1:]):
            with self.assertRaises((ValueError,PermissionError)):
                self.compare(self.risk,bad)
