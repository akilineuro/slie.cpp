"""Optional numerical checks for read-only window revision studies."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from experiments.window_evaluation import batch, grade
from experiments.window_projection import rivals, store


class Projection(unittest.TestCase):
    def test_highest_and_most_eroded_are_distinct(self):
        ids, a, b = rivals(np.array([5, 4, 0]), np.array([4, 4.5, 3.5]), 0)
        self.assertEqual(ids, [1, 2])
        np.testing.assert_array_equal(a, [1, 5])
        np.testing.assert_array_equal(b, [-0.5, 0.5])

    def test_repeated_rival(self):
        ids, *_ = rivals(np.array([1, 2]), np.array([3, 2]), 1)
        self.assertEqual(ids, [0])

    def test_bad_logits(self):
        a = np.array([1, 2])
        for b, winner in ((a, 0), (np.ones(3), 1), (np.array([np.nan, 2]), 1)):
            with self.assertRaises(ValueError):
                rivals(a, b, winner)

    def test_mask_cannot_grow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "edits").mkdir()
            np.array([0, 2, 0, 4], dtype="<f4").tofile(root / "edits/a.bin")
            store(root, root / "ok", {"a": [1, 3]}, [2, 4], [1, 3])
            np.testing.assert_array_equal(
                np.fromfile(root / "ok/a.bin", "<f4"), [0, 1, 0, 3]
            )
            with self.assertRaises(AssertionError):
                store(root, root / "bad", {"a": [0, 3]}, [2, 4], [1, 3])

    def test_mixed_batch_line_and_cutoff(self):
        engine = Mock()
        engine.submit.side_effect = [1, 2]

        def event(key, piece, finish):
            return SimpleNamespace(
                id=key,
                generated=1,
                prompt_tokens=65,
                cached_tokens=64,
                finish=finish,
                piece=piece,
                token=2,
            )

        engine.tick.return_value = [event(2, b"b", "length"), event(1, b"a\n", None)]
        values = batch(engine, [(0, "x", 65, 3), (1, "y", 65, 1)], 64)
        engine.cancel.assert_called_once_with(1)
        panel = SimpleNamespace(
            targets=[("repair", 2, b"a\n"), ("repair", 2, b"b")],
            completion=SimpleNamespace(answers=[b"a", b"b"]),
        )
        streams = {k: [values[0], values[1]] for k in ("plain", "cached")}
        result = grade(streams, SimpleNamespace(prompts=[]), panel)
        self.assertEqual(result["first"]["catalog"]["repair"], [True, True])
        self.assertEqual(result["complete"]["plain"]["repair"], [True, False])
