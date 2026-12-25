"""Check that an exported edit can only affect measured target rows and columns."""

import hashlib
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp.deployment import Deployment, LearningWorker
from slie_cpp.weight_audit import selected_weights


class SelectionAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.slie"
        self.layout = SimpleNamespace(hidden=5, vocab=3)

    def audit(self, a, b, count=2, rank=1):
        tag = b"SLIEPOS1" if rank == 1 else b"SLIEPOS2"
        header = struct.pack("<8sIIIf", tag, 5, 3, rank, rank) + bytes(96)
        payload = header + struct.pack(f"<{len(a) + len(b)}f", *a, *b)
        digest = hashlib.sha256(payload).digest()
        self.path.write_bytes(payload + digest)
        return selected_weights(self.path, digest.hex(), self.layout, {1, 2}, count)

    def test_mask(self):
        self.assertEqual(self.audit([0, 0.5, 0, -1, 0], [0, 1, 0]), {1: [1, 3]})
        self.assertEqual(
            self.audit([1, 0, 0, 0, 0, 0, 0, 0, 0, 1], [0, 0, 1, 0, 0, 1], rank=2),
            {1: [0], 2: [4]},
        )
        with self.assertRaises(ValueError):
            selected_weights(self.path, "0" * 64, self.layout, {1, 2}, 2)

    def test_reject_other_rows_or_bad_mask(self):
        for b in ([1, 0, 0], [0, 0, 0], [0, 1, 1], [0, -1, 0], [0, 0.5, 0]):
            with self.assertRaises(ValueError):
                self.audit([0, 0.5, 0, 0, -1], b)
        for a in ([0] * 5, [1] * 5, [0, float("nan"), 1, 0, 0], [0, 0, 0, 1, 0]):
            with self.assertRaises(ValueError):
                self.audit(a, [0, 1, 0])

    def test_requires_protection(self):
        with self.assertRaises(ValueError):
            LearningWorker(
                Deployment(object(), "local"),
                "fit",
                "m",
                ".",
                lambda c: None,
                debug_select=True,
            )


if __name__ == "__main__":
    unittest.main()
