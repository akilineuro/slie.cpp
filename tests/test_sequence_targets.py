import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from slie_cpp.deployment import Repair
from slie_cpp.evaluation.checkpoint import Completion
from slie_cpp.learning_runtime import PublicTask
from slie_cpp.sequence_targets import answer, bind_tasks, interiors, pieces


class Targets(unittest.TestCase):
    policy = Completion((b"x",), 3, "line")
    record = Repair("public", 100, 1, (1, 2, 3, 4))

    def test_stop(self):
        table = {
            1: (False, b"x"),
            2: (False, b"\n\n"),
            3: (True, b"<stop>"),
            4: (False, b"\nextra"),
            5: (False, b""),
        }
        self.assertEqual(answer([1, 2], table, "line"), b"x")
        self.assertEqual(answer([1, 2, 3], table, "eos"), b"x\n\n")
        self.assertEqual(answer([1, 3], table, "line"), b"x")
        for ids in ([1], [1, 2, 3], [1, 3, 2], [1, 4], [1, 5, 3], [3]):
            with self.assertRaises(PermissionError):
                answer(ids, table, "line")
        with self.assertRaises(PermissionError):
            answer([1, 2], table, "eos")

    def test_budget(self):
        r = self.record
        single = replace(r, ids=(1, 2))
        self.assertEqual(interiors([single], None), ())
        self.assertEqual(interiors([r], self.policy), ((1, 2), (1, 2, 3)))
        for records, policy in (
            ([r], None),
            ([r, single], self.policy),
            ([r], replace(self.policy, max_tokens=2)),
            ([r] * 86, self.policy),
            ([replace(r, ids=(1,) * 30003, first=30000)], self.policy),
        ):
            with self.assertRaises(PermissionError):
                interiors(records, policy)

    @patch("slie_cpp.sequence_targets.subprocess.check_output")
    def test_authority(self, run):
        t = PublicTask("a", 3, 100, True, "public", (1, 1, 2, 3, 4))
        args = ("original", Path("."))
        run.return_value = "1\n"
        bind_tasks(*args, [t], self.policy)
        with self.assertRaises(ValueError):
            bind_tasks(*args, [replace(t, max_tokens=2)], self.policy)
        run.return_value = "2\n"
        with self.assertRaises(PermissionError):
            bind_tasks(*args, [t], self.policy)
        for raw in ("1\t1\t\n", "1\t0\t78\n1\t1\t\n", "1\t2\t78\n"):
            run.return_value = raw
            with self.assertRaises(ValueError):
                pieces(*args, {1, 2})

    @patch("slie_cpp.sequence_targets.subprocess.check_output")
    def test_single_prompt_identity(self, run):
        t = PublicTask("a", 1, 100, True, "public", (1, 1, 2))
        args = ("original", Path("."))
        run.return_value = "1\n"
        bind_tasks(*args, iter([t]), None)
        run.assert_called_once_with(
            [Path("slie"), "tokenize-batch", "original"], input="61\n", text=True
        )
        bind_tasks(*args, [t], self.policy)
        for raw in ("", "1\n1\n", "2\n", "invalid\n"):
            run.return_value = raw
            with self.assertRaises((PermissionError, ValueError)):
                bind_tasks(*args, [t], None)
        with self.assertRaises(ValueError):
            bind_tasks(
                *args,
                [t, replace(t, max_tokens=3, canonical=(1, 1, 2, 3))],
                self.policy,
            )

    @patch("slie_cpp.sequence_targets.subprocess.check_output")
    def test_native_batch_limits(self, run):
        t = PublicTask("a", 1, 100, True, "public", (1, 1, 2))
        run.side_effect = lambda *args, input, text: "1\n" * input.count("\n")
        for tasks, rows in (
            ([t] * 4097, [4096, 1]),
            ([replace(t, prompt="x" * 65536)] * 16, [15, 1]),
        ):
            run.reset_mock()
            bind_tasks("original", Path("."), tasks, None)
            inputs = [c.kwargs["input"] for c in run.call_args_list]
            self.assertEqual([s.count("\n") for s in inputs], rows)
            self.assertTrue(all(len(s) <= 2 << 20 for s in inputs))
