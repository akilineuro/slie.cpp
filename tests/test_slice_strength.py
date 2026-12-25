from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import slice_strength as s
from experiments import slice_strength_holdout as h


def panel(gains,losses=0):
    return [losses,gains,list(range(gains)),list(range(losses))]


def scores():
    return {a:{seed:dict(fit=panel(1),renamed=panel(0),controls=panel(0))
               for seed in s.SEEDS} for a in s.GRID}


class TestStrength(unittest.TestCase):
    def test_minimum_dose_and_worst_seed(self):
        rows=scores()
        self.assertEqual(s.choose(rows),250)
        rows[500][17]["renamed"]=panel(5)
        self.assertEqual(s.choose(rows),250)
        rows[500][101]["renamed"]=panel(1)
        self.assertEqual(s.choose(rows),500)
        rows[500][17]["controls"]=panel(2,1)
        self.assertEqual(s.choose(rows),250)

    def test_missing_or_failed_conditions(self):
        rows=scores()
        for amount in s.GRID:
            rows[amount][101]["fit"]=panel(0)
        self.assertEqual(s.choose(rows),0)
        del rows[750][17]
        with self.assertRaises(ValueError):
            s.choose(rows)

    def test_reference_coverage(self):
        from experiments.slice_strength_budget import REFERENCE
        tasks=h.PANELS["reworded"]+h.PANELS["novel"]
        self.assertEqual(len(tasks),len(REFERENCE))
        bank={h.q.prompt(t):{"raw":(" "+REFERENCE[t[0]]+"\n").encode().hex()} for t in tasks}
        self.assertEqual(h.wins(tasks,bank),set(REFERENCE))

    def test_panel_specs(self):
        self.assertEqual(len(set(map(s.q.prompt,h.TASKS))),33)
        for task in h.TASKS:
            if task in h.CONTROLS:
                continue
            for n in range(65):
                for k in range(n+1):
                    self.assertEqual(h.expected(task,n,k,False),h.expected(task,n,k,True))

    def test_gate(self):
        row=dict(novel=panel(1),reworded=panel(1),controls=panel(0))
        self.assertTrue(h.gate([row,row]))
        self.assertFalse(h.gate([row,dict(row,novel=panel(0))]))
        self.assertFalse(h.gate([row,dict(row,controls=panel(2,1))]))
        self.assertFalse(h.gate([row]))
