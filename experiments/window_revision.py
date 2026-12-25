"""Single offline projection per archived proposal, using only planning inputs."""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from slie_cpp.guard_coverage import check_bank
from slie_cpp.planning_guards import PlanningBank

from experiments.direction_panel import measure
from experiments.guard_transfer import BUILD, FOLDERS, MODEL, archive, read, sha
from experiments.window_coverage import save

PIN = "51680f08a7b170a8ef3f3631d95b06f67771d350ff7bf47893e976986ee93f3f"


def planning():
    path = Path("runs/window-04/native/base.json")
    if sha(path) != PIN:
        raise ValueError("changed planning manifest")
    frozen = read(path)
    models, clean, reserved = archive()
    if models != frozen["models"]:
        raise ValueError("changed sources")
    profile = Path("runs/coverage-04/transfer/predictions/clean.npz")
    bank = PlanningBank(
        "synthetic",
        models["A"],
        frozen["profile"],
        tuple(map(tuple, clean)),
        frozen["limit"],
        time.time() + 3600,
        True,
        frozen["window"],
        True,
    )

    def check():
        check_bank(bank, "synthetic", models["A"], profile, reserved)

    plan = bank.prepare(MODEL, BUILD, check, reserved=reserved)
    if (
        list(map(len, plan.targets)) != frozen["lengths"]
        or list(map(list, plan.chosen)) != frozen["choices"]["window"]
    ):
        raise ValueError("parent replay differs")
    return plan, check, models


def export(edits, path):
    if path.exists():
        raise FileExistsError(path)
    digest = subprocess.check_output(
        [BUILD / "slie-attention-weights", MODEL, edits, path, "--internal"], text=True
    ).strip()
    if sha(path) != digest:
        raise ValueError("export mismatch")
    return digest


def positions(plan):
    return [
        (list(x + y[:j]), j, token)
        for x, y in zip(plan.bank.prefixes, plan.targets, strict=True)
        for j, token in enumerate(y)
    ]


def capture(out):
    plan, check, models = planning()
    rows = positions(plan)
    metadata = {
        "planning": plan.input_id(),
        "parent": models["A"],
        "models": models,
        "rows": len(rows),
        "rule": "one projection using highest candidate rival and worst half-gap residual per position, plus norm-matched scaling",
    }
    save(out / "method.json", metadata)
    for label in models:
        check()
        if label == "A":
            model = MODEL
        else:
            folder = FOLDERS[label]
            model = folder / "candidate.gguf"
            with tempfile.TemporaryDirectory(dir=out) as work:
                if export(folder / "edits", Path(work) / "copy.gguf") != models[label]:
                    raise ValueError("unreproducible proposal")
        measure(out, label, model, models[label], {"planning": [x for x, _, _ in rows]})
        if label == "A":
            np.testing.assert_array_equal(
                np.load(out / "A.npy").argmax(axis=1), [token for _, _, token in rows]
            )
    check()
    save(out / "capture.json", {k: sha(out / (k + ".npy")) for k in models})


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
