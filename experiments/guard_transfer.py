"""Repeat the frozen comparison on archived edits of the original Qwen."""

import shutil
import sys
from pathlib import Path

import numpy as np
from slie_cpp.internal_debug import load_decoder
from slie_cpp.profile_inputs import verify_inputs

from experiments.ancestor_trial import tokenize
from experiments.direction_trial import open_space, predict
from experiments.general_eval import panel as general
from experiments.guard_coverage_trial import save, trial
from experiments.guard_forecast import BUILD, ROOT, measure, panel, read, sha, splits
from experiments.profile_trial import MODEL

FOLDERS = {
    name: Path("runs") / folder
    for name, folder in [
        ("auto", "internal-auto-01"),
        ("behavior", "behavior-01/run"),
        ("rivals", "behavior-01/rivals"),
        ("isolation", "isolation-01/run"),
        ("joint", "joint-01/run"),
    ]
}


def archive():
    parent = sha(MODEL)
    if parent != "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32":
        raise ValueError("wrong original")
    models = {"A": parent}
    references = {
        f"{k}/{field}/{i}": p for k, field, i, p, _ in general() if k != "choice"
    }
    prompts = set()
    reserved = [x for rows in panel(ROOT).values() for x in rows]
    for arm, folder in FOLDERS.items():
        protocol = read(folder / "protocol.json")
        candidate = (folder / "candidate.sha256").read_text().strip()
        train = read(folder / "training.json")
        if protocol["models"] != [parent, candidate] or train["model"] != parent:
            raise ValueError("archive mismatch " + arm)
        models[arm] = candidate
        reserved.extend(row["x"] for row in train["rows"])
        for path in folder.glob("*protocol*.json"):
            data = read(path)
            if isinstance(data, list):
                prompts.update(row["prompt"] for row in data)
            elif "records" in data:
                for name, group in data["records"].items():
                    if name == "general":
                        prompts.update(references[row["case"]] for row in group)
                    else:
                        prompts.update(row["prompt"] for row in group)
            elif "tasks" in data:
                prompts.update(data["tasks"])
                prompts.update(row[0] for row in data["instructions"])
            else:
                prompts.update(data["prompts"])
    reserved.extend(tokenize(sorted(prompts)))
    clean = splits()[0]
    if set(map(tuple, clean)).intersection(map(tuple, reserved)):
        raise PermissionError("archive overlap")
    return models, clean, reserved


def run(root):
    models, clean, reserved = archive()
    source = root / "predictions"
    source.mkdir(parents=True)
    profile = Path("runs/input-binding-05/a32.npz")
    if (
        sha(profile)
        != "df363a4b3868e2166cba212a6e6851e89420d6556a8cff696aeacf80bd45a338"
    ):
        raise ValueError("wrong profile")
    verify_inputs(profile, models["A"], clean)
    shutil.copyfile(profile, source / "clean.npz")
    groups = {"profile": clean}
    measure(source, "A", MODEL, models["A"], groups)
    base = np.load(source / "A.npy", allow_pickle=False)
    net, _ = load_decoder(MODEL, source, BUILD)
    for arm, folder in FOLDERS.items():
        space, delta = open_space(net, folder, models["A"])
        predict(space, delta, groups, base, source / (arm + ".pred.npy"))
    paths = ["clean.npz", "A.npy", *(a + ".pred.npy" for a in FOLDERS)]
    save(source / "inputs.json", {p: sha(source / p) for p in paths})
    del net, space
    trial(source, root / "trial", models, clean, reserved, MODEL, FOLDERS)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
