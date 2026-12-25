"""Project once inside each original sparse mask. No task outcomes are read here."""

import sys
import tempfile
from pathlib import Path

import numpy as np
from slie_cpp.directions import revise_decisions
from slie_cpp.internal_debug import load_decoder

from experiments.direction_trial import open_space
from experiments.window_revision import (
    BUILD,
    FOLDERS,
    MODEL,
    export,
    planning,
    positions,
    read,
    save,
    sha,
)


def rivals(parent, edited, winner):
    if (
        parent.shape != edited.shape
        or parent.ndim != 1
        or len(parent) < 2
        or not np.isfinite([parent, edited]).all()
        or int(parent.argmax()) != winner
    ):
        raise ValueError("invalid native planning logits")
    before = float(parent[winner]) - parent.astype(float)
    after = float(edited[winner]) - edited.astype(float)
    before[winner] = after[winner] = np.inf
    residual = after.copy()
    mask = np.arange(len(before)) != winner
    residual[mask] -= 0.5 * before[mask]
    ids = sorted({int(after.argmin()), int(residual.argmin())})
    return ids, before[ids], after[ids]


def store(folder, edits, masks, initial, values):
    edits.mkdir(parents=True)
    offset = 0
    for name, indices in masks.items():
        source = np.fromfile(folder / "edits" / (name + ".bin"), "<f4")
        end = offset + len(indices)
        np.testing.assert_array_equal(np.flatnonzero(source), indices)
        np.testing.assert_array_equal(source[indices], initial[offset:end])
        target = np.zeros_like(source)
        target[indices] = values[offset:end]
        target.tofile(edits / (name + ".bin"))
        offset = end
    if offset != len(values) or len(values) != len(initial):
        raise ValueError("edit length mismatch")


def project(out, arm, folder, models, rows, base, edited, check):
    model = folder / "candidate.gguf"
    if sha(model) != models[arm] or sha(MODEL) != models["A"]:
        raise ValueError("changed source")
    net, _ = load_decoder(model, out, BUILD)
    space, delta = open_space(net, folder, models["A"])
    gradients = []
    old = []
    new = []
    for i, (tokens, _, winner) in enumerate(rows):
        if i % 16 == 0:
            check()
            print(arm, i, flush=True)
        ids, before, after = rivals(base[i], edited[i], winner)
        gradients.extend(space.margin_gradients(tokens, winner, ids))
        old.extend(before)
        new.extend(after)
    check()
    revised, stats = revise_decisions(delta, gradients, old, new)
    scaled = (delta.astype(float) * stats["norm_fraction"]).astype("<f4")

    def norm(x):
        return float(np.linalg.norm(x.astype(float)))

    if not np.isclose(norm(revised), norm(scaled), atol=0, rtol=1e-6) or max(
        norm(revised), norm(scaled)
    ) > norm(delta):
        raise ArithmeticError("invalid norm control")
    masks = read(folder / "selection.json")["mask"]
    result = {
        "raw": models[arm],
        "coordinates": len(delta),
        "norm": norm(delta),
        "mask": sha(folder / "selection.json"),
        "revision": stats,
    }
    for kind, values in (("projected", revised), ("scaled", scaled)):
        edits = out / arm / kind / "edits"
        store(folder, edits, masks, delta, values)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            digest = export(edits, Path(tmp) / "candidate.gguf")
        result[kind] = {"model": digest, "norm": norm(values)}
    if sha(model) != models[arm] or sha(MODEL) != models["A"]:
        raise ValueError("changed checkpoint")
    return result


def run(out):
    plan, check, models = planning()
    method = read(out / "method.json")
    if plan.input_id() != method["planning"] or models != method["models"]:
        raise ValueError("changed inputs")
    traces = positions(plan)
    captures = read(out / "capture.json")

    def load(label):
        path = out / (label + ".npy")
        if (
            sha(path) != captures[label]
            or read(out / (label + ".json"))["model"] != models[label]
        ):
            raise ValueError("changed capture")
        return np.load(path, mmap_mode="r", allow_pickle=False)

    base = load("A")
    frozen = {
        "method": sha(out / "method.json"),
        "planning": plan.input_id(),
        "parent": models["A"],
        "arms": {},
    }
    for arm, folder in FOLDERS.items():
        path = out / (arm + "-frozen.json")
        result = project(out, arm, folder, models, traces, base, load(arm), check)
        save(path, result)
        frozen["arms"][arm] = result
        print(arm, result["revision"], flush=True)
    check()
    save(out / "frozen.json", frozen)
    print("pin", sha(out / "frozen.json"), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
