"""Integration checks using the local replay fixtures when present."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(
    Path("runs/phase-c-select/comparison.json").exists(), "requires archived C run"
)
class CombinedReplay(unittest.TestCase):
    def test_discovery_uses_only_earlier_losses(self):
        from experiments.phase_b_probe import discover
        from experiments.phase_c_compare import ROOT, read

        expected = {
            (r["bank"], r["tag"], r["index"])
            for r in read(ROOT / "comparison.json")["cases"]
            if r["bank"] != "fresh" and r["passed"].get("base") and not r["passed"]["C"]
        }
        found = discover(ROOT / "evaluation")
        self.assertEqual(expected, {(r["bank"], r["tag"], r["index"]) for r in found})

    def test_audit_rejects_unreported_change(self):
        from experiments import phase_d_compare as driver

        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires training environment")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "repair/e2").mkdir(parents=True)
            (root / "auto").mkdir()
            (root / "derived.json").write_text(json.dumps({"key": [0]}))
            np.array([1, 2], "<f4").tofile(root / "repair/e2/key.bin")
            np.array([0, 0], "<f4").tofile(root / "auto/key.bin")
            with (
                patch.object(driver, "ROOT", root),
                patch.object(driver, "OUT", root),
                patch.object(
                    driver, "check", return_value=({"reverted": 1}, {"keys": ["key"]})
                ),
                self.assertRaisesRegex(ValueError, "unexpected repair"),
            ):
                driver.audit()

    def test_no_losses_retains_source(self):
        from experiments.phase_d import sha, unchanged

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deltas = root / "deltas"
            deltas.mkdir()
            (deltas / "key.bin").write_bytes(b"edit")
            model = root / "selected.gguf"
            model.write_bytes(b"checkpoint")

            def export(folder, target):
                self.assertEqual((folder / "key.bin").read_bytes(), b"edit")
                target.write_bytes(model.read_bytes())
                return sha(target)

            unchanged(root, model, deltas, export)
            self.assertEqual(
                json.loads((root / "derived.json").read_text()), {"key": []}
            )
            self.assertEqual(
                json.loads((root / "frozen.json").read_text())["reverted"], 0
            )
