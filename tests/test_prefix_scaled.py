from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from prefix_scaled import GRID, SEEDS, select


class PrefixScaleTests(unittest.TestCase):
    def setUp(self):
        self.grid = {s:{str(n):dict(exact=[]) for n in GRID} for s in SEEDS}

    def test_agreement_across_seeds(self):
        self.grid["101"]["125"]["exact"] = [16,17]
        self.grid["202"]["125"]["exact"] = [42,43]
        for s in SEEDS:
            self.grid[s]["250"]["exact"] = [16,42]
            self.grid[s]["375"]["exact"] = [42,43]
            self.grid[s]["500"]["exact"] = [16,17]
        self.assertEqual(select(self.grid),375)

    def test_secondary_coverage(self):
        for s in SEEDS:
            self.grid[s]["250"]["exact"] = [16,17]
            self.grid[s]["500"]["exact"] = [16,17,42]
        self.assertEqual(select(self.grid),500)

    def test_missing_scores(self):
        del self.grid["101"]["875"]
        with self.assertRaises(KeyError):
            select(self.grid)
