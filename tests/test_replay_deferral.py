import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from audit_replay_deferral import SECOND, decisions, due, run, trial


class DeferralChecks(unittest.TestCase):
    def test_schedule_and_plan(self):
        old = trial.spec
        with patch.object(run, "original_spec", return_value={"hashes": {}}), run.settings():
            plan = trial.spec()
            self.assertEqual(plan["pressure"], run.SETTINGS)
            self.assertEqual(plan["tail_rate"], 5)
            self.assertEqual(len(plan["hashes"]), 2)
            times = [trial.due(i, trial.RATE) for i in range(trial.TOTAL)]
            self.assertEqual(times[:4], [0]*4)
            self.assertEqual(times[131], 8*SECOND)
            self.assertEqual(times[-1], 23_800_000_000)
            self.assertEqual(sum(SECOND <= t < 8*SECOND for t in times), 112)
        self.assertIs(trial.spec, old)

    def test_reconstruct(self):
        cfg = dict(pressure=run.SETTINGS)
        data = dict(mode="deferred", work=dict(requested=SECOND, origin=0, begin=3_100_000_000),
                    ticks=[[800_000_000, SECOND, [[1, 3, "aa", None, 8192, 1]], [3, 0]],
                           [SECOND, 2*SECOND, [[1, 4, "bb", "length", 8192, 2]], [0, 0]]],
                    samples=[[900_000_000, 3, 0], [2*SECOND, 0, 1_100_000_000]],
                    polls=[[SECOND, False], [2_900_000_000, False], [3_100_000_000, True]])
        self.assertEqual(decisions(data, cfg), 2.1)
        for row, col, value in [(0, 1, 0), (1, 2, 0), (0, 0, 10)]:
            corrupt = copy.deepcopy(data)
            corrupt["samples"][row][col] = value
            with self.assertRaises(RuntimeError):
                decisions(corrupt, cfg)
        for polls in ([[SECOND, True]], [[SECOND, False]], [[2_900_000_000, True]],
                      [[3_100_000_000, False], [3_200_000_000, True]]):
            with self.assertRaises(RuntimeError):
                decisions(data | dict(polls=polls), cfg)
