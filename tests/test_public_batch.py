import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

from slie_cpp.bit_witness import check
from slie_cpp.learning_runtime import PublicTask
from slie_cpp.public_batch import TrainingPair, prepare


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tasks = tuple(
            PublicTask(f"p{i}", 2, time.time() + 100, True, "demo", (1, i, 9, 10))
            for i in range(4)
        )
        self.parent = "a" * 64
        self.auth = Mock(return_value=True)
        self.output = dict(
            zip(
                self.tasks,
                [b" a & b\n", b" b & a\n", b" a | b\n", b" a &"],
                strict=True,
            )
        )
        self.probe = Mock(side_effect=lambda t, _: self.output[t])
        self.check = lambda t, b: check(("&", "", "a", "b"), b)
        for key, result in (
            ("sha", self.parent),
            ("pieces", {9: (False, b" a & b"), 10: (False, b"\n")}),
            ("bind_task_tokens", None),
        ):
            self.enterContext(
                patch("slie_cpp.public_batch." + key, return_value=result)
            )

    def batch(self, tasks=None, **options):
        return prepare(
            "model",
            "build",
            self.tasks if tasks is None else tasks,
            scope="demo",
            parent=self.parent,
            authorize=self.auth,
            reproduce=self.probe,
            check=self.check,
            **options,
        )

    def test_credential_exclusion_before_callbacks(self):
        self.check = Mock()
        with self.assertRaisesRegex(PermissionError, "^public lesson excluded$"):
            self.batch((replace(self.tasks[0], prompt="password=synthetic"),))
        self.auth.assert_not_called()
        with patch("slie_cpp.public_batch.pieces", return_value={9: (False,b"api_key=synthetic"), 10: (False,b"\n")}):
            with self.assertRaisesRegex(PermissionError, "^public lesson excluded$"):
                self.batch()
        self.probe.assert_not_called()
        self.output[self.tasks[0]] = b"password=synthetic"
        with self.assertRaisesRegex(PermissionError, "^public lesson excluded$"):
            self.batch()
        self.check.assert_not_called()

    def contrast(self):
        tasks = (
            self.tasks[0],
            replace(self.tasks[1], prompt="and(a,b)"),
            replace(self.tasks[2], prompt="or(a,b)", canonical=(1, 2, 11, 10)),
        )
        self.output.update({tasks[1]: b" b & a\n", tasks[2]: b" a & b\n"})
        self.check = lambda t, b: check(("|" if t == tasks[2] else "&", "", "a", "b"), b)
        self.enterContext(patch("slie_cpp.public_batch.pieces", return_value={
            9: (False, b" a & b"), 10: (False, b"\n"), 11: (False, b" a | b"),
        }))
        return tasks

    def test_unpaired_filter(self):
        tasks = self.contrast()
        b = self.batch(tasks)
        b._ready()
        self.assertEqual(b.outcomes, ("replay", "equivalent", "repair"))
        self.assertEqual([r[0] for r in b.selected], [tasks[0], tasks[2]])

    def test_required_contrast(self):
        tasks = self.contrast()
        pair = TrainingPair(1, 2, "a,b")
        self.assertNotIn("a,b", repr(pair))
        for output in (b" b & a\n", b" a &", b" a | b\n"):
            self.output[tasks[1]] = output
            with self.assertRaisesRegex(PermissionError, "missing exact"):
                self.batch(tasks, training_pairs=(pair,))
        self.output[tasks[1]] = b" a & b\n"
        b = self.batch(tasks, training_pairs=(pair,))
        b._ready()
        self.assertEqual(b.outcomes, ("replay", "replay", "repair"))
        self.assertEqual([r[0] for r in b.selected], list(tasks))
        self.output[tasks[2]] = b" a | b\n"
        with self.assertRaisesRegex(PermissionError, "missing exact"):
            self.batch(tasks, training_pairs=(pair,))

    def test_invalid_contrast(self):
        tasks = self.contrast()
        p = TrainingPair(1, 2, "a,b")
        for pairs in ((), [p], (p, p), (replace(p, repair=1),),
                      (replace(p, replay=True),), (replace(p, operand="c"),)):
            with self.assertRaises(ValueError):
                self.batch(tasks, training_pairs=pairs)
        self.probe.assert_not_called()

    def test_duplicate_answer_contrast(self):
        tasks = self.contrast()
        last = replace(tasks[2], canonical=(1, 2, 9, 10))
        self.output[last] = b" a | b\n"
        self.output[tasks[1]] = b" a & b\n"
        with self.assertRaisesRegex(PermissionError, "distinct answers"):
            self.batch((*tasks[:2], last), training_pairs=(TrainingPair(1, 2, "a,b"),))

    def test_selection(self):
        b = self.batch()
        self.assertEqual(b.outcomes, ("replay", "equivalent", "repair", "unproven"))
        self.assertEqual(b.batch_size, 1)
        self.assertEqual([t for t, *_ in b.selected], list(self.tasks[::2]))
        self.assertNotIn("p0", repr(b))
        with patch("slie_cpp.public_batch.Assessment.freeze") as frozen:
            frozen.return_value = SimpleNamespace(
                original=self.parent,
                completion=SimpleNamespace(stop="line", max_tokens=2),
                encoded=((99,), (0,), (2,), (1,), (50,)),
            )
            with self.assertRaisesRegex(PermissionError, "overlaps"):
                b.freeze(
                    "model",
                    "build",
                    "header",
                    retention=[("p1", 3, b"a", b"a")],
                    held_out=[("h", 4, b"x", b"x")],
                )
            self.assertEqual(
                frozen.call_args.args[3]["repair"],
                [("p0", 9, b" a & b"), ("p2", 9, b" a & b")],
            )
            self.assertEqual(
                frozen.call_args.kwargs["completion"].answers,
                (b" a & b", b" a & b", b"a", b"x"),
            )

    def test_authority(self):
        t = self.tasks[0]
        for invalid in (
            replace(t, consent=False),
            replace(t, scope="other"),
            replace(t, expires=0),
            replace(t, max_tokens=1),
        ):
            with self.assertRaises(PermissionError):
                self.batch((invalid,))
        self.auth.return_value = 1
        with self.assertRaises(PermissionError):
            self.batch()
        self.probe.assert_not_called()

    def test_revocation(self):
        def withdraw(task, _):
            self.auth.return_value = False
            return self.output[task]

        self.probe.side_effect = withdraw
        with self.assertRaises(PermissionError):
            self.batch()
        self.assertEqual(self.probe.call_count, 1)

    def test_no_manufactured_roles(self):
        for task in self.tasks:
            with self.assertRaisesRegex(PermissionError, "exact replay"):
                self.batch((task,))._ready()
        self.check = lambda t, b: check(("^", "", "a", "b"), b)
        with self.assertRaisesRegex(PermissionError, "canonical"):
            self.batch()

    def test_separate_original_integrity(self):
        original = Path("baseline")
        baseline = "b" * 64
        with patch("slie_cpp.public_batch.sha", side_effect=lambda p:
                   baseline if p == original else self.parent):
            batch = self.batch(original_model=original)
        self.assertEqual(batch.original, baseline)
        self.assertEqual(batch.parent, self.parent)
        with self.assertRaisesRegex(PermissionError, "original changed"):
            batch.freeze("model", "build", "header", retention=[], held_out=[])
        with (
            patch("slie_cpp.public_batch.sha", side_effect=[self.parent, baseline]),
            patch("slie_cpp.public_batch.Assessment.freeze") as freeze,
            self.assertRaisesRegex(PermissionError, "tokenizer changed"),
        ):
            freeze.return_value.encoded = ((1,),)
            freeze.return_value.bank.encode.return_value = ((2,),)
            batch.freeze("model", "build", "header", retention=[], held_out=[])
        self.assertEqual(freeze.call_args.args[0], original)

    def test_reproduction(self):
        b = self.batch()
        worker = SimpleNamespace(
            parent=self.parent,
            _batch_size=1,
            _deployment=SimpleNamespace(_scope="demo"),
            _assessment=SimpleNamespace(
                repair_roots={(0,), (2,)},
                original=self.parent,
                completion=SimpleNamespace(stop="line", max_tokens=2),
                encoded=((99,), (0,), (2,), (55,)),
            ),
        )
        with patch("slie_cpp.public_batch.LearningRuntime") as factory:
            factory.return_value._sequence_roles = {
                self.tasks[0]: True,
                self.tasks[2]: False,
            }
            verify = Mock(return_value=SimpleNamespace(replay_only=False))
            b.runtime(worker, verify)
            fresh = factory.call_args.args[2]
            t = self.tasks[2]
            self.assertIsNone(fresh(t, self.output[t], "other"))
            self.assertIsNone(fresh(t, b" a ^ b\n", self.parent))
            self.assertIs(fresh(t, self.output[t], self.parent), verify.return_value)
            self.output[t] = b" b & a\n"
            self.assertIsNone(fresh(t, self.output[t], self.parent))
            verify.assert_called_once()
            self.auth.return_value = False
            self.assertIsNone(fresh(t, self.output[t], self.parent))
