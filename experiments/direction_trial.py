"""Preflight a frozen edit. Only the calibration partition enters the projection."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from slie_cpp.directions import EditSpace, project, protect_decisions
from slie_cpp.internal_debug import load_decoder

from experiments.direction_panel import BUILD, measure, panel, read, sha


def native(out, label, groups, model):
    path = out / (label + ".npy")
    meta = read(out / (label + ".json"))
    if (
        meta["capture"] != sha(path)
        or meta["model"] != model
        or list(meta["groups"].items()) != [(k, len(v)) for k, v in groups.items()]
    ):
        raise ValueError("changed probe")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def open_space(net, folder, expected):
    selection = read(folder / "selection.json")
    if selection["model"] != expected:
        raise ValueError("wrong parent")
    masks = selection["mask"]
    space = EditSpace(net, masks)
    parts = []
    for key, indices in masks.items():
        delta = np.fromfile(folder / "edits" / (key + ".bin"), "<f4")
        if (
            len(delta) != space.weights[key].size
            or np.flatnonzero(delta).tolist() != indices
        ):
            raise ValueError("invalid edit")
        parts.append(delta[indices])
    return space, np.concatenate(parts)


def predict(space, delta, groups, base, path):
    tangent = space.expand(delta)
    rows = []
    for name, inputs in groups.items():
        for tokens in inputs:
            start, change = space.derivative(tokens, tangent)
            if start.shape != base.shape[1:] or not np.isfinite([start, change]).all():
                raise ValueError("invalid tangent")
            rows.append(change.copy())
        print(path.stem, name, len(rows), flush=True)
    with path.open("xb") as f:
        np.save(f, np.stack(rows))


def scaled_edits(root, arm, folder, path, scale):
    edits = path / "edits"
    edits.mkdir()
    total = matched = 0.0
    for source in (root / arm / "edits").glob("*.bin"):
        delta = np.fromfile(source, "<f4")
        scaled = (delta * scale).astype("<f4")
        projected = np.fromfile(folder / "edits" / source.name, "<f4")
        if len(projected) != len(scaled) or np.any(projected[delta == 0]):
            raise ValueError("mask changed")
        total += np.sum(np.square(scaled, dtype=float))
        matched += np.sum(np.square(projected, dtype=float))
        scaled.tofile(edits / source.name)
    if not total or not np.isclose(total, matched, atol=0, rtol=1e-6):
        raise ValueError("norm mismatch")
    return edits


def control(root, out, arm, groups, parent, expected, method="project"):
    """Keep the archived direction but match the projected update's Euclidean norm."""
    folder = out / (arm + "-" + method)
    label = arm + ("-scaled" if method == "project" else "-decision-scaled")
    scale = read(folder / "projection.json")["norm_fraction"]
    if not 0 < scale <= 1 + 1e-6:
        raise ValueError("invalid scale")
    with tempfile.TemporaryDirectory(dir=out) as work:
        path = Path(work)
        edits = scaled_edits(root, arm, folder, path, scale)
        candidate = path / "probe.gguf"
        digest = subprocess.check_output(
            [BUILD / "slie-attention-weights", parent, edits, candidate, "--internal"],
            text=True,
        ).strip()
        measure(out, label, candidate, digest, groups)
    with (out / (label + ".pred.npy")).open("xb") as f:
        np.save(f, np.load(out / (arm + ".pred.npy"), allow_pickle=False) * scale)
    if sha(parent) != expected:
        raise ValueError("parent changed")


def run(root, out, arm, action):
    groups = panel(root)
    ids = read(root / "report.json")["models"]
    parent = root / "A" / "candidate.gguf"
    if sha(parent) != ids["A"] or sha(root / arm / "candidate.gguf") != ids[arm]:
        raise ValueError("changed checkpoint")
    base = native(out, "A", groups, ids["A"])
    if action in ("scaled", "decision-scaled"):
        control(
            root,
            out,
            arm,
            groups,
            parent,
            ids["A"],
            "project" if action == "scaled" else "decision",
        )
        return
    net, _ = load_decoder(parent, out, BUILD)
    space, delta = open_space(net, root / arm, ids["A"])
    if action == "original":
        predict(space, delta, groups, base, out / (arm + ".pred.npy"))
    elif action in ("project", "decision"):
        if next(iter(groups)) != "calibration":
            raise ValueError("wrong calibration order")
        label = arm + "-" + action
        if action == "decision":
            with np.load(out / (arm + ".constraints.npz"), allow_pickle=False) as m:
                if (
                    str(m["parent"]) != ids["A"]
                    or str(m["arm"]) != ids[arm]
                    or not np.array_equal(delta, m["proposal"])
                ):
                    raise ValueError("changed constraints")
                reduced, metrics = protect_decisions(delta, m["rows"], m["gaps"])
        else:
            gradients = []
            for i, tokens in enumerate(groups["calibration"]):
                gradients.extend(space.contrasts(tokens, base[i]))
            reduced, metrics = project(delta, gradients)
        print(metrics, flush=True)
        path = out / label
        path.mkdir()
        edits = path / "edits"
        edits.mkdir()
        for key, tensor in space.expand(reduced).items():
            np.asarray(tensor).tofile(edits / (key + ".bin"))
        (path / "projection.json").write_text(json.dumps(metrics, allow_nan=False))
        predict(space, reduced, groups, base, out / (label + ".pred.npy"))
        with tempfile.TemporaryDirectory(dir=out) as work:
            candidate = Path(work) / "probe.gguf"
            digest = subprocess.check_output(
                [
                    BUILD / "slie-attention-weights",
                    parent,
                    edits,
                    candidate,
                    "--internal",
                ],
                text=True,
            ).strip()
            measure(out, label, candidate, digest, groups)
    else:
        raise ValueError("invalid action")
    if sha(parent) != ids["A"]:
        raise ValueError("parent changed")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
