"""Optional NumPy and MLX profiling tests."""

import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from slie_cpp.profile import SensitivityProfile, observe
from slie_cpp.profile_inputs import verify_inputs

from experiments.profile_check import indices, rank_corr


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.shapes = {"m": (2, 3)}
        self.sha = "ab" * 32
        self.profile = SensitivityProfile(self.sha, self.shapes)
        self.row = {"m": np.array([6, 3, 4, 3, 2], dtype=float)}

    def test_constant_size_repeated_stream(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            self.profile.add(self.row)
            self.profile.save(path / "one")
            for _ in range(1023):
                self.profile.add(self.row)
            self.profile.save(path / "many")
            self.assertEqual(
                (path / "one").stat().st_size, (path / "many").stat().st_size
            )
            self.assertEqual(self.profile.nbytes, 40)
            loaded = SensitivityProfile.load(path / "many", self.sha, self.shapes)
            self.assertEqual(loaded.count, 1024)
            self.assertAlmostEqual(loaded.importance("m", 0, 0), 24 / 9)
            self.assertEqual(np.load(path / "many").files, ["meta", "count", "energy"])
            with self.assertRaises(ValueError):
                SensitivityProfile.load(path / "many", "cd" * 32, self.shapes)
            with self.assertRaises(ValueError):
                SensitivityProfile.load(path / "many", self.sha, {"m": (3, 2)})
            with self.assertRaises(FileExistsError):
                self.profile.save(path / "many")

    def test_bound_profile_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a, b = [1, 2], [3, 4]
            self.profile.add(self.row, tokens=a)
            self.profile.save(root / "one")
            loaded = SensitivityProfile.load(root / "one", self.sha, self.shapes)
            loaded.add(self.row, tokens=b)
            loaded.save(root / "two")
            self.assertEqual(
                (root / "one").stat().st_size, (root / "two").stat().st_size
            )
            verify_inputs(root / "two", self.sha, [a, b])
            for other in ([b, a], [[1], [2, 3, 4]], [a], [a, b, a]):
                with self.assertRaises(PermissionError):
                    verify_inputs(root / "two", self.sha, other)
            with self.assertRaises(PermissionError):
                verify_inputs(root / "two", "bb" * 32, [a, b])
            loaded.add(self.row)
            loaded.save(root / "partial")
            with self.assertRaises(PermissionError):
                verify_inputs(root / "partial", self.sha, [a, b, a])
            with (
                zipfile.ZipFile(root / "one") as first,
                zipfile.ZipFile(root / "two", "a") as second,
            ):
                self.assertEqual(
                    first.namelist(), ["meta.npy", "count.npy", "energy.npy"]
                )
                second.comment = first.comment
            with self.assertRaises(ValueError):
                SensitivityProfile.load(root / "two", self.sha, self.shapes)

    def test_invalid_rejected(self):
        for v in [
            np.zeros(4),
            np.ones(5),
            np.array([1, 1, 3, -1, 0]),
            np.full(5, np.inf),
        ]:
            with self.assertRaises(ValueError):
                self.profile.add({"m": v})
        self.assertEqual(self.profile.count, 0)
        self.assertEqual(self.profile.energy["m"].sum(), 0)
        with self.assertRaises(ValueError):
            self.profile.factors("m")

    def test_importance(self):
        self.profile.add(self.row)
        self.assertEqual(indices(self.profile, "m", "high", 1, None).tolist(), [0])
        self.assertEqual(indices(self.profile, "m", "low", 1, None).tolist(), [5])
        self.assertAlmostEqual(rank_corr([1, 1, 2], [2, 2, 1]), -1.0)

    def test_unlabeled_gradient(self):
        import mlx.core as mx

        class Model:
            def __init__(self):
                self.w = {"token_embd.weight": mx.ones((3, 2))}
                self.candidates = {"m": mx.array([[1.0, 2.0], [0.1, 0.3]])}

            def logits(self, w, tokens):
                return w.get("m", self.candidates["m"]) @ mx.array([1.0, 2.0])

        model = Model()
        result = observe(model, [1], 2)
        np.testing.assert_allclose(result["m"], [5, 5, 2, 8])
        for prefix in [[], [1, 2, 3], [-1], [3], [True]]:
            with self.assertRaises(ValueError):
                observe(model, prefix, 2)


if __name__ == "__main__":
    unittest.main()
