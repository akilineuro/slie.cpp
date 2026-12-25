from contextlib import redirect_stdout
from io import StringIO
import unittest
from scripts.cycle_trial import OLD, NEW, evaluate


class CycleTrial(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for i, (op, _, a, b, _) in enumerate(OLD+NEW):
            good = f" {a} {op} {b}".encode().hex()
            base = "00" if i <= len(OLD) else good
            prior = "00" if i == len(OLD) else good
            self.rows.append(["PRED", base, prior, good])

    def check(self):
        with redirect_stdout(StringIO()):
            return evaluate("\n".join(" ".join(row) for row in self.rows))

    def test_retention_required(self):
        self.assertTrue(self.check())
        for row in self.rows:
            old = row[3]
            row[3] = "00"
            self.assertFalse(self.check())
            row[3] = old

    def test_reject_incomplete_or_drifting_baselines(self):
        self.rows[0][2] = "00"
        with self.assertRaises(ValueError):
            self.check()
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.check()

    def test_no_credit_for_recovering_first_update_loss(self):
        self.rows[len(OLD)][1] = self.rows[len(OLD)][3]
        self.assertFalse(self.check())

    def test_matched_names_and_distinct_tasks(self):
        self.assertEqual(len(set(t[1] for t in OLD+NEW)), len(OLD+NEW))
        for i in range(4):
            self.assertEqual([NEW[i+j][0] for j in (0,4,8)], list("|^&"))
            self.assertEqual(len(set(NEW[i+j][2:4] for j in (0,4,8))), 1)
