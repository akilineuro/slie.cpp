import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from slie_cpp.sparse_checkpoint import _payload, save


class SparseCheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "delta"
        self.layout = SimpleNamespace(
            tensors={"a": SimpleNamespace(shape=(2, 2))},
            computation_graph=lambda: SimpleNamespace(candidates={"a": "attn"}),
        )

    def payload(self, vals, expected=None):
        data = struct.pack(f"<{len(vals)}f", *vals)
        self.path.write_bytes(data)
        return _payload(
            "base",
            self.layout,
            {"a": (self.path, expected or hashlib.sha256(data).hexdigest())},
        )

    def test_sorted_exact_delta_bits(self):
        self.assertEqual(
            self.payload([0, 1, -0.0, -1]),
            b"SLIE_SPARSE_V1 base 1\na 2\n1 1065353216\n3 3212836864\n",
        )
        self.assertEqual(self.payload([0] * 4), b"SLIE_SPARSE_V1 base 1\na 0\n")

    def test_bad_sources(self):
        for values in ([0] * 3, [float("nan")] * 4, [float("inf")] * 4):
            with self.assertRaises(ValueError):
                self.payload(values)
        with self.assertRaises(ValueError):
            self.payload([0] * 4, "wrong")
        for bad in ({}, {"unknown": (self.path, "bad")}):
            with self.assertRaises(ValueError):
                _payload("base", self.layout, bad)

    def test_never_replace_existing_file(self):
        model = self.root / "source.gguf"
        model.write_bytes(b"original")
        dest = self.root / "existing.sliepack"
        dest.write_bytes(b"previous")
        with self.assertRaises(FileExistsError):
            save(model, hashlib.sha256(b"original").hexdigest(), {}, dest)
        self.assertEqual(dest.read_bytes(), b"previous")
