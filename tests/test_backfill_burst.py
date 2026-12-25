import random
import unittest

from experiments.backfill_burst import expected


class BackfillTests(unittest.TestCase):
    def test_fill_without_splitting(self):
        left={1:23,2:192,3:10,4:41,5:31}
        service=dict.fromkeys(left,0)
        self.assertEqual(expected(left,service,64,False),{1:23})
        self.assertEqual(expected(left,service,64,True),{1:23,3:10,5:31})
        self.assertEqual(expected({3:15,2:96},{2:0,3:1},64,True),{2:64})

    def test_budget_and_oldest_progress(self):
        rng=random.Random(127)
        for _ in range(100):
            budget=rng.randint(64,256)
            remaining={i:rng.randint(1,512) for i in range(32)}
            last=dict.fromkeys(remaining,0)
            for step in range(1,513):
                plan=expected(remaining,last,budget,True)
                self.assertLessEqual(sum(plan.values()),budget)
                self.assertIn(min(remaining,key=lambda i:(last[i],i)),plan)
                for i,n in plan.items():
                    self.assertEqual(n,min(remaining[i],64))
                    remaining[i]-=n
                    last[i]=step
                    if not remaining[i]:
                        del remaining[i]
                if not remaining:
                    break
            self.assertFalse(remaining)
