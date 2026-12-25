"""Check every selected FP32 sum and every unselected GGUF tensor payload."""

import json
from pathlib import Path

import numpy as np
from bake_heads_weights import raw, tensors
from slie_cpp.evaluation.engine import sha

ROOT = Path("runs/phase-c-select")


def run():
    base = Path("models/qwen.gguf")
    target = ROOT / "selected.gguf"
    plan = json.loads((ROOT / "candidate.json").read_text())
    frozen = json.loads((ROOT / "frozen.json").read_text())
    if (
        sha(target) != plan["model"]
        or plan != {**frozen, "model": plan["model"]}
        or frozen["selection"] != sha(ROOT / "selection.json")
    ):
        raise ValueError("candidate mismatch")
    verify(base, target, plan, ROOT / "repair/e2", ROOT)


def verify(base, target, plan, deltas, out):
    original, exported = map(tensors, (base, target))
    if original.keys() != exported.keys() or not set(plan["keys"]) <= original.keys():
        raise ValueError("tensor inventory mismatch")
    changes = {}
    with base.open("rb") as src, target.open("rb") as dst:
        for key, t in original.items():
            u = exported[key]
            data = raw(dst, u)
            if t[1:3] != u[1:3]:
                raise ValueError(key)
            if key not in plan["keys"]:
                if u[0] != t[0] or data != raw(src, t):
                    raise ValueError(key)
                continue
            parent = np.fromfile(ROOT / "weights" / (key + ".bin"), "<f4")
            delta = np.fromfile(deltas / (key + ".bin"), "<f4")
            result = np.frombuffer(data, "<f4")
            if (
                u[0] != "F32"
                or not np.isfinite(result).all()
                or parent.shape != delta.shape
                or not np.array_equal(parent + delta, result)
                or np.array_equal(parent, result)
            ):
                raise ValueError(key)
            changes[key] = int(np.count_nonzero(result != parent))
    summary = {
        "tensors": len(original),
        "unchanged": len(original) - len(changes),
        "changed_entries": sum(changes.values()),
        "per_matrix": changes,
    }
    with (out / "audit.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(summary)


if __name__ == "__main__":
    run()
