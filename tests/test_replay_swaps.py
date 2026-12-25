from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from replay_swaps import banks, select
from replay_step_size import score, AMOUNTS


class SwapTests(unittest.TestCase):
    def test_replacements(self):
        swaps, fresh = banks()
        self.assertEqual(len(set(dict(swaps+fresh))), 56)
        fixed = [("dev", i, "x", "y") for i in range(2)]
        spare = [("replay", i, "q", "a") for i in range(3)]
        src = dict(replay=fixed+spare)
        wrong = [" 0\n"]*len(swaps)
        self.assertEqual(select(src, swaps, wrong), fixed+spare)
        right = [f" {n}\n" for _, n in swaps]
        rows = select(src, swaps, right)
        self.assertEqual(rows[:2], fixed)
        self.assertEqual([r[1] for r in rows[2:]], [0, 2, 1])
        wrong[2] = right[2]
        rows = select(src, swaps, wrong)
        self.assertEqual(rows[-2:], spare[1:])
        self.assertEqual(rows[2], ("swap", 2, swaps[2][0], right[2]))
        with self.assertRaises(ValueError):
            select(src, swaps, right[:-1])

    def test_selection(self):
        ids = list(map(str, range(len(AMOUNTS)+1)))
        rows = [[1, 7, 8], [1, 8, 9]]
        lines = ["row position adapter target predicted nll piece_hex"]
        for i, (_, _, token) in enumerate(rows):
            for name in ["base", *ids]:
                # First step misses the repair, second changes replay, third ties loss.
                predicted = token + int((i == 0 and name in ("0", "1")) or (i == 1 and name == "2"))
                nll = 1 if name in ("0", "3") else 0.5
                lines.append(f"{i}\t1\t{name}\t{token}\t{predicted}\t{nll}\t61")
        raw = "\n".join(lines)
        result = score(raw, rows, 1, ids)
        self.assertEqual(result["chosen"], 500)
        self.assertEqual(result["drift"][2], 1)
        self.assertIsNone(score(raw.replace("0.5", "1"), rows, 1, ids)["chosen"])
        for bad in [raw+"\nextra", raw.replace("0.5", "nan"), raw.replace("base", "0")]:
            with self.assertRaises(ValueError):
                score(bad, rows, 1, ids)
