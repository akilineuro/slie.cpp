import unittest

from experiments.restore_worker import classify, direct_examples, examples, ordering


class VerifiedOrdering(unittest.TestCase):
    def test_held_out_is_disjoint_and_balanced(self):
        train, transfer = examples()
        previous, _ = direct_examples()
        self.assertEqual(len({p for p, _ in train + transfer + previous}), 24)
        for bank in (train, transfer):
            self.assertEqual(len(bank), 8)
            for i, (_, key) in enumerate(bank):
                self.assertEqual(classify(key, *ordering(i)), "equivalent")
                self.assertEqual(classify(key, not ordering(i)[0], ordering(i)[1]), "wrong")
            for i in range(0, len(bank), 4):
                self.assertEqual({ordering(j) for j in range(i,i+4)},
                                 {(False,False),(False,True),(True,False),(True,True)})

    def test_ties_and_unverified_outputs(self):
        self.assertEqual(classify(" <= right", False), "wrong")
        self.assertEqual(classify(" >= right", True), "wrong")
        for raw in ("", " < other", " < right < 10", " < right()", " == True",
                    " < right # trailing", " < right\npass", " < right" + " "*256):
            self.assertEqual(classify(raw, False), "unknown")

    def test_review_requires_matched_start_and_bounded_correction(self):
        from experiments.restore_review import check_pair
        first = [dict(step=0, loss=5), dict(step=1, loss=4)]
        correction = dict(applied=True, change_fraction=0.25, norm_ratio=1.0)
        trial = [first[0], dict(first[1], restoration=correction), dict(step=2)]
        check_pair(first, trial)
        for key in ("change_fraction", "norm_ratio"):
            with self.assertRaises(ValueError):
                check_pair(first, [first[0], dict(first[1], restoration={**correction, key: 1.01}), trial[2]])
        with self.assertRaises(ValueError):
            check_pair(first, [first[0], dict(trial[1], loss=1), trial[2]])
        with self.assertRaises(ValueError):
            check_pair(first, trial[:2])
