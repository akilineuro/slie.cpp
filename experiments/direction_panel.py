"""Approved synthetic calibration and read-only evaluation, with pinned native logits."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from slie_cpp.evaluation.engine import sha

from experiments.ancestor_eval import read
from experiments.interference_capture import PIN, tokenize
from experiments.profile_trial import BUILD, splits


def panel(root):
    if sha(root / "protocol.json") != PIN:
        raise ValueError("unexpected trial")
    old = read(root / "protocol.json")
    unused, cal, test = splits()
    binary = tokenize(
        [
            f"The {name} has a {mark}. Does the {name} have a stripe? Answer:"
            for name in ("vase", "flag", "bowl", "shirt")
            for mark in ("stripe", "dot")
        ]
    )
    calibration = cal + binary
    groups = {k: [r["x"] for r in v] for k, v in old["encoded"]["plain"].items()}
    for j, k in enumerate(("code", "language", "geography", "format")):
        groups[k] = test[8 * j : 8 * j + 8]
    all_inputs = unused + calibration + [x for v in groups.values() for x in v]
    if len(set(map(tuple, all_inputs))) != len(all_inputs):
        raise ValueError("overlapping prompts")
    return {"calibration": calibration, **groups}


def capture(root, out, label):
    groups = panel(root)
    model = root / label / "candidate.gguf"
    digest = read(root / "report.json")["models"][label]
    measure(out, label, model, digest, groups, read(root / f"{label}.plain.json"))


def measure(out, label, model, digest, groups, saved=None):
    if sha(model) != digest:
        raise ValueError("wrong model")
    lines = [" ".join(map(str, x)) for rows in groups.values() for x in rows]
    raw = subprocess.check_output(
        [BUILD / "slie-logit-probe", model], input=("\n".join(lines) + "\n").encode()
    )
    values = np.frombuffer(raw, dtype="<f4").reshape(len(lines), -1)
    if not np.isfinite(values).all() or sha(model) != digest:
        raise ValueError("invalid native capture")
    if saved is not None:
        if saved["model"] != digest or saved["protocol"] != PIN:
            raise ValueError("wrong archive")
        i = 0
        for name, rows in groups.items():
            if name in saved["records"]:
                expected = [r["tokens"][0] for r in saved["records"][name]]
                np.testing.assert_array_equal(
                    np.argmax(values[i : i + len(rows)], axis=1), expected
                )
            i += len(rows)
    path = out / (label + ".npy")
    with path.open("xb") as f:
        np.save(f, values)
    meta = {
        "model": digest,
        "capture": sha(path),
        "groups": {k: len(v) for k, v in groups.items()},
    }
    with (out / (label + ".json")).open("x") as f:
        json.dump(meta, f, indent=2)
    print(label, values.shape, flush=True)


if __name__ == "__main__":
    for label in ("A", "protected", "ordinary"):
        capture(Path(sys.argv[1]), Path(sys.argv[2]), label)
