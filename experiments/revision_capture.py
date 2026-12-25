"""Measure native rival gaps and local derivatives at each archived proposal."""

import sys
import time
from pathlib import Path

import numpy as np
from slie_cpp.guard_coverage import check_bank
from slie_cpp.internal_debug import load_decoder
from slie_cpp.planning_guards import PlanningBank

from experiments.direction_trial import open_space
from experiments.guard_forecast import (
    ARMS,
    BUILD,
    PARENT,
    ROOT,
    inputs,
    measure,
    read,
    sha,
)

ARCHIVE = Path("runs/coverage-04")


def rivals(before, current):
    if (
        before.ndim != 1
        or before.shape != current.shape
        or len(before) < 3
        or not np.isfinite([before, current]).all()
    ):
        raise ValueError("invalid planning scores")
    winner = int(before.argmax())
    others = [
        i for i in np.argsort(-current, kind="stable")[:3].tolist() if i != winner
    ][:2]
    old = before[winner].astype(float) - before
    new = current[winner].astype(float) - current
    others.extend(i for i in np.flatnonzero(new < old / 2).tolist() if i not in others)
    return winner, others, old[others], new[others]


def planning():
    models, _, clean, reserved = inputs()
    profile = ARCHIVE / "predictions/clean.npz"
    digest = read(ARCHIVE / "predictions/inputs.json")["clean.npz"]
    bank = PlanningBank(
        "synthetic",
        models["A"],
        digest,
        tuple(map(tuple, clean)),
        8,
        time.time() + 1800,
        True,
    )

    def check():
        check_bank(bank, "synthetic", models["A"], profile, reserved)

    check()
    return models, clean, check


def capture(out):
    models, clean, check = planning()
    for name in ("A", *ARMS):
        path = ROOT / name / "candidate.gguf"
        check()
        measure(out, name, path, models[name], {"profile": clean})
        archive = (
            ARCHIVE / ("predictions" if name == "A" else "trial") / (name + ".npy")
        )
        if sha(archive) != sha(out / archive.name):
            raise ValueError("planning scores changed")
    before = np.load(out / "A.npy", allow_pickle=False)
    for arm in ARMS:
        check()
        current = np.load(out / (arm + ".npy"), allow_pickle=False)
        model = ROOT / arm / "candidate.gguf"
        net, _ = load_decoder(model, out, BUILD)
        space, proposal = open_space(net, ROOT / arm, models["A"])
        with np.load(
            Path("runs/directions-04") / (arm + ".constraints.npz"), allow_pickle=False
        ) as prior:
            np.testing.assert_array_equal(prior["proposal"], proposal)
        rows = []
        old = []
        new = []
        pairs = []
        for i, tokens in enumerate(clean):
            winner, others, a, b = rivals(before[i], current[i])
            if len(others) > 32:
                raise ValueError("too many rivals for bounded revision")
            rows.extend(space.margin_gradients(tokens, winner, others))
            old.extend(a)
            new.extend(b)
            pairs.extend((i, winner, r) for r in others)
        check()
        if sha(model) != models[arm] or sha(PARENT) != models["A"]:
            raise ValueError("changed checkpoint")
        with (out / (arm + ".npz")).open("xb") as f:
            np.savez(
                f,
                proposal=proposal,
                rows=np.asarray(rows, dtype=float),
                old=old,
                new=new,
                pairs=pairs,
                parent=models["A"],
                model=models[arm],
                selection=sha(ROOT / arm / "selection.json"),
            )
        print(arm, len(rows), sum(np.asarray(new) < np.asarray(old) / 2), flush=True)
        del net, space


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
