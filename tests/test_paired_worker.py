"""Frozen planning comparisons must preserve coverage and account for rejected fits."""
import unittest
from experiments.paired_worker import examples
from experiments.paired_worker_review import check_rows, rejection


class PairedWorkerTests(unittest.TestCase):
    def test_disjoint_balanced_tasks(self):
        train, test = examples()
        self.assertEqual(len(set(p for p, _ in train + test)), 16)
        for bank in (train, test):
            for a,b in zip(bank[::2],bank[1::2],strict=True):
                self.assertEqual(a[0].splitlines()[0], b[0].splitlines()[0])
                self.assertEqual((a[1],b[1]),(" True"," False"))

    def test_both_contexts_must_cover_the_same_task(self):
        design = dict(model="m", budget=5, factor_bytes=42, profile="p", guard_rows=2,
                      repairs=[([3],[4])], replay=[([5],[6])])
        meta = dict(model="m", budget=5, factor_bytes=42, profile_sha256="p",
                    protect_rivals=True, rows=[
                        dict(x=[3], target=4, repair=True),
                        dict(x=[5], target=6, repair=False, guard="confidence"),
                        dict(x=[1, 3], target=8, repair=False, guard="profile"),
                        dict(x=[7, 1], target=8, repair=False, guard="profile")])
        def review(arm):
            return check_rows(design,meta,arm,((1,),(2,)),((7,1),(7,2)))
        self.assertEqual(review("paired"), [[0],[0]])
        with self.assertRaises(ValueError):
            review("plain")
        meta["rows"][-1]["x"] = [7,2]
        with self.assertRaises(ValueError):
            review("paired")
        meta["rows"][-1]["x"] = [2]
        self.assertEqual(review("plain"), [[0,1],[]])
        meta["rows"][0]["target"] = 6
        with self.assertRaises(ValueError):
            review("plain")

    def test_rejection_requires_no_eligible_improvement(self):
        history = [dict(step=0, loss=2, eligible=True, protection={"profile":dict(passed=True,lost=0)}),
                   dict(step=1, loss=1, eligible=False, protection={"profile":dict(passed=False,lost=1)})]
        self.assertEqual(rejection(history)["lost_winner_steps"], {"profile":1})
        history[-1]["eligible"] = True
        with self.assertRaises(ValueError):
            rejection(history)
