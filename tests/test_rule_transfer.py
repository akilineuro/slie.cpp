"""Isolated fixtures for contract generation and paired supervision."""

import unittest

from slie_cpp.rule_transfer import contract, ordered_batch, paired_batch
from slie_cpp.session_learning import Experience
from slie_cpp.string_compat import request

from experiments.transfer_session import evaluation


class TransferTests(unittest.TestCase):
    def test_neutral_contract(self):
        a, b = [
            contract(m, "test", "x", "fn", neutral=True)
            for m in ("removeprefix", "removesuffix")
        ]
        self.assertEqual(a.prompt.splitlines()[0], b.prompt.splitlines()[0])
        code = "x[len(arg):] if x.startswith(arg) else x"
        self.assertTrue(a.check(code, "evaluation").passed)
        self.assertFalse(b.check(code, "evaluation").passed)

    def test_order_and_disjoint_panel(self):
        guard = Experience(request("upper", "test").prompt, " text.upper()", False)
        repair = Experience(
            request("removeprefix", "test").prompt,
            " text[len(prefix):] if text.startswith(prefix) else text",
            True,
        )
        rows, ops = paired_batch([guard, repair], "test")
        self.assertEqual(ops, ["upper"])
        self.assertEqual(len({r.prompt for r in rows}), len(rows))
        self.assertEqual(rows[-1].answer, rows[-2].answer)
        tasks, novel = evaluation(ops, {r.prompt for r in rows})
        self.assertNotIn("removeprefix+upper", tasks)
        self.assertIn("upper>removeprefix", novel)
        self.assertFalse(
            tasks["upper>removeprefix"].check(rows[-1].answer, "evaluation").passed
        )
        with self.assertRaises(ValueError):
            evaluation(ops, {tasks["upper>removeprefix"].prompt})

    def test_no_repair(self):
        with self.assertRaises(ValueError):
            paired_batch([], "test")

    def test_ordered_batch(self):
        guard = Experience(request("upper", "test").prompt, " text.upper()", False)
        repair = Experience(
            request("removeprefix", "test").prompt,
            " text[len(prefix):] if text.startswith(prefix) else text",
            True,
        )
        rows, ops = ordered_batch([guard, repair], "test")
        self.assertEqual(ops, ["upper"])
        self.assertEqual(len(rows), 9)
        forward, reverse = rows[-2:]
        self.assertEqual(forward.prompt.splitlines()[0], reverse.prompt.splitlines()[0])
        for rev, correct, wrong in [
            (False, forward, reverse),
            (True, reverse, forward),
        ]:
            task = contract(
                "removeprefix", "test", "text", "a", "upper", neutral=True, reverse=rev
            )
            self.assertTrue(task.check(correct.answer, "evaluation").passed)
            self.assertFalse(task.check(wrong.answer, "evaluation").passed)
        tasks, novel = evaluation(ops, {r.prompt for r in rows}, ordered=True)
        self.assertNotIn("upper>removeprefix", tasks)
        self.assertNotIn("removeprefix+upper", tasks)
        self.assertNotIn("blind/upper/0", novel)
        with self.assertRaises(ValueError):
            ordered_batch([repair], "test")

    def test_fresh_tasks_have_order_witnesses(self):
        from slie_cpp.string_compat import cases

        tasks, _ = evaluation([], set(), ordered=True)
        for name in ("strip", "lstrip", "rstrip"):
            trim = getattr(str, name)
            self.assertTrue(
                any(
                    trim(s.removeprefix(p)) != trim(s).removeprefix(p)
                    for s, p in cases(2, "evaluation")
                )
            )
            keys = [f"fresh/1/{name}/{n}" for n in (0, 1)]
            self.assertEqual(len({tasks[k].prompt.splitlines()[0] for k in keys}), 1)
