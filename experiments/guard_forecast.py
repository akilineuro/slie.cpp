"""Read-only preflight of two frozen sparse edits on approved synthetic inputs."""

import json
import sys
from pathlib import Path

import numpy as np
from slie_cpp.internal_debug import load_decoder
from slie_cpp.profile import SensitivityProfile, collect
from slie_cpp.profile_inputs import verify_inputs

from experiments.direction_panel import BUILD, measure, panel, read, sha, splits
from experiments.direction_trial import open_space, predict

ROOT = Path("runs/ancestor-04")
ARMS = ("ordinary", "protected")
PARENT = ROOT / "A/candidate.gguf"


def inputs():
    if (
        sha(ROOT / "report.json")
        != "e321ecf271814725b5e300539b0e3fb363b2c3a557fc1ef827fb785a89c4c391"
    ):
        raise ValueError("unexpected archive")
    models = read(ROOT / "report.json")["models"]
    if sha(PARENT) != models["A"]:
        raise ValueError("wrong parent")
    groups = panel(ROOT)
    raw = read(ROOT / "protocol.json")
    reserved = [x for group in groups.values() for x in group]
    reserved.extend(
        row["x"] for group in raw["encoded"]["header"].values() for row in group
    )
    training = set()
    for name in ("A", *ARMS):
        train = read(ROOT / name / "training.json")
        if name in ARMS and train["profile_sha256"] != sha(ROOT / "parent.npz"):
            raise ValueError("unmatched archive profile")
        training.update(tuple(row["x"]) for row in train["rows"])
    full = splits()[0]
    clean = [x for x in full if tuple(x) not in training]
    if len(clean) != 24 or set(map(tuple, full)) & training != set(
        map(tuple, raw["guards"])
    ):
        raise ValueError("unexpected training overlap")
    return models, full, clean, reserved + list(training)


def prepare(out):
    models, full, clean, _ = inputs()
    out.mkdir()
    net, cfg = load_decoder(PARENT, out, BUILD)
    checkpoint = models["A"]
    context = int(cfg["context_length"])
    fresh = collect(net, checkpoint, full, context)
    old = SensitivityProfile.load(ROOT / "parent.npz", checkpoint, fresh.shapes)
    if fresh.count != old.count or fresh.count != 32:
        raise ValueError("profile count mismatch")
    for name in old.energy:
        np.testing.assert_array_equal(old.energy[name], fresh.energy[name])
    print("32 original profile rows reproduced", flush=True)
    path = out / "clean.npz"
    collect(net, checkpoint, clean, context).save(path)
    verify_inputs(path, checkpoint, clean)
    groups = {"profile": clean}
    measure(out, "A", PARENT, checkpoint, groups)
    base = np.load(out / "A.npy", allow_pickle=False)
    for arm in ARMS:
        space, delta = open_space(net, ROOT / arm, checkpoint)
        with np.load(
            Path("runs/directions-04") / (arm + ".constraints.npz"), allow_pickle=False
        ) as record:
            if str(record["parent"]) != checkpoint or str(record["arm"]) != models[arm]:
                raise ValueError("wrong edit origin")
            np.testing.assert_array_equal(delta, record["proposal"])
        predict(space, delta, groups, base, out / (arm + ".pred.npy"))
    if sha(PARENT) != checkpoint:
        raise ValueError("parent changed")
    paths = ["clean.npz", "A.npy", *(a + ".pred.npy" for a in ARMS)]
    with (out / "inputs.json").open("x") as f:
        json.dump({p: sha(out / p) for p in paths}, f, indent=2)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
