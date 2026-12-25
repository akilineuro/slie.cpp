import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class Transfer(unittest.TestCase):
    def test_roles(self):
        from experiments.variant_transfer import eligible, measure

        controls = np.eye(8)[:2]
        x = np.tile(np.eye(8)[2:5], (8, 1))
        good, fixed = measure(controls, x, x)
        self.assertTrue(eligible(good))
        self.assertEqual(good["threshold_hits"], 24)
        changed = x.copy()
        changed[[5, 6]] = x[[6, 5]]
        bad, _ = measure(controls, x, changed, fixed)
        self.assertFalse(eligible(bad))
        self.assertEqual(bad["threshold_hits"], 22)

    def test_stop_rules(self):
        from experiments import variant_transfer as v

        spec = {
            "costs": {"a": 10, "b": 10},
            "guards": [0],
            "panels": {
                stage: [[offset + i] * 12 for i in range(4)]
                for stage, offset in (("selection", 10), ("confirmation", 20))
            },
        }
        for fail in ("selection", "serial", "confirmation", None):
            with TemporaryDirectory() as tmp, patch.object(v, "OUT", Path(tmp)):
                (v.OUT / "protocol.json").write_text("{}")
                seen = []

                def read(mode, keys, rows, last, failure=fail, seen=seen):
                    seen.append((mode, keys, rows[0]))
                    base = np.tile(np.eye(8)[2:5], (2, 1)) if last else np.eye(8)[:1]
                    if (
                        failure == "serial"
                        and mode == "serial"
                        and rows[0] == 12
                        or failure == "selection"
                        and rows[0] == 12
                        or failure == "confirmation"
                        and rows[0] == 22
                    ):
                        base = base[::-1]
                    return {k: base for k in keys}

                result = v.decide(spec, read)
                self.assertEqual(result["passed"], fail is None)
                self.assertEqual(
                    any(i >= 20 for _, _, i in seen),
                    fail not in ("selection", "serial"),
                )
                self.assertTrue(
                    all(
                        keys == ["a"] for m, keys, i in seen if i >= 20 or m == "serial"
                    )
                )
