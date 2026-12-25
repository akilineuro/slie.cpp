"""Small deterministic CPU graph for a full numerical child proposal."""

import importlib.util
import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from slie_cpp.evaluation.engine import sha
from slie_cpp.shared_trainer import run


@unittest.skipUnless(
    importlib.util.find_spec("mlx") and importlib.util.find_spec("numpy"),
    "requires the numerical training environment",
)
class Trainer(unittest.TestCase):
    def test_child_produces_only_bound_delta(self):
        import mlx.core as mx

        name = "blk.0.attn_v.weight"

        class Net:
            analysis = True
            graph = SimpleNamespace(
                nodes=[SimpleNamespace(family="attn", tensors=(name,), inputs=("x",))]
            )

            def __init__(self):
                self.w = self.candidates = {name: mx.zeros((2, 2))}

            def logits(self, changes, prompt, observe=None):
                x = mx.array([[[1.0, 0.0] if prompt == [1] else [0.0, 1.0]]])
                if observe:
                    observe(SimpleNamespace(name="x"), x)
                return changes.get(name, self.w[name]) @ x[0, 0]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            parent.write_bytes(b"fixture")
            source = root / "shared.json"
            source.write_text(
                json.dumps(
                    {
                        "parent": sha(parent),
                        "projection": name,
                        "budget": 4,
                        "rows": [
                            {"x": [1], "repair": True, "target": 1},
                            {"x": [2], "repair": False, "target": 0},
                        ],
                    }
                )
            )
            with patch(
                "slie_cpp.internal_debug.load_decoder", return_value=(Net(), {})
            ):
                self.assertEqual(run(parent, root, source, sha(source)), 0)
            delta = root / "proposal.bin"
            a, b, c, d = struct.unpack("<ffff", delta.read_bytes())
            self.assertAlmostEqual(c - a, 2.0)
            self.assertEqual((b, d), (0.0, 0.0))
            self.assertEqual(
                json.loads((root / "receipt.json").read_bytes()),
                {"request": sha(source), "delta": sha(delta)},
            )
            self.assertFalse((root / "candidate.gguf").exists())
