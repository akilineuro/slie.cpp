"""Check donor selection and paired evaluation independent of checkpoint scores."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch


@unittest.skipUnless(
    find_spec("bake_heads_eval") and find_spec("slie_cpp"),
    "requires local experiment environment",
)
class IncrementalTests(unittest.TestCase):
    def test_select_retains_parent_when_both_correct(self):
        from experiments.phase_i_capture import select

        def answer(token, ok):
            return {"raw": "20", "ids": [1, token], "ok": ok}

        tasks = [[0, 1, "a", "b", str(i)] for i in range(4)]
        donor = [answer(2, ok) for ok in [True, True, False, False]]
        parent = [answer(3, ok) for ok in [False, True, True, False]]
        with patch("experiments.phase_i_capture.grade", lambda bank, row: row["ok"]):
            paths, losses = select([("demo", "plain", tasks, donor, parent)])
        self.assertEqual([r["ids"] for r in paths], [[1, 2], [1, 3], [1, 3]])
        self.assertEqual(len(losses), 1)
        self.assertEqual(
            (losses[0]["target"], losses[0]["wrong"], losses[0]["prefix"]), (2, 3, [1])
        )

    def test_paired_losses_even_when_totals_match(self):
        from experiments.phase_i_compare import score

        result = score(
            [{"G": True, "H": False, "I": True}, {"G": False, "H": True, "I": False}]
        )
        self.assertEqual(result["H"], {"score": 1, "lost": 1, "gained": 1})

    def test_new_panel_balance(self):
        from collections import Counter

        from experiments.phase_i_unseen import tasks

        rows = list(tasks())
        self.assertEqual(len({t[-1] for t in rows}), 64)
        self.assertEqual(Counter(t[0] for t in rows), {i: 16 for i in range(4)})
