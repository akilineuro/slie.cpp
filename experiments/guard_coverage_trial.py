"""Freeze guard choices before observing any archived candidate predictions."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from slie_cpp.guard_coverage import (
    check_bank,
    coverage,
    forecast,
    margins,
    prioritize_warnings,
)
from slie_cpp.planning_guards import PlanningBank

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


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)


def run(source, out):
    models, _, clean, reserved = inputs()
    trial(
        source, out, models, clean, reserved, PARENT, {arm: ROOT / arm for arm in ARMS}
    )


def trial(source, out, models, clean, reserved, model, folders, *, flexible=False):
    parent = models["A"]
    files = read(source / "inputs.json")
    expected = {"clean.npz", "A.npy", *(a + ".pred.npy" for a in folders)}
    if set(files) != expected or any(sha(source / k) != h for k, h in files.items()):
        raise ValueError("changed preflight inputs")
    path = source / "clean.npz"
    bank = PlanningBank(
        "synthetic",
        parent,
        files["clean.npz"],
        tuple(map(tuple, clean)),
        8,
        time.time() + 900,
        True,
    )

    def authorize():
        check_bank(bank, "synthetic", parent, path, reserved)

    authorize()
    base = np.load(source / "A.npy", allow_pickle=False)
    if base.shape != (len(clean), 151936):
        raise ValueError("unexpected parent vocabulary")
    winners = base.argmax(axis=1)

    def choose():
        guards = bank.decisions(model, BUILD, authorize)
        indices = [clean.index(row["x"]) for row in guards]
        if [row["target"] for row in guards] != winners[indices].tolist():
            raise ValueError("inconsistent parent winner")
        choices = {}
        for arm in folders:
            delta = np.load(source / (arm + ".pred.npy"), allow_pickle=False)
            choices[arm] = {"confidence": indices, **forecast(bank, base, delta)}
            if flexible:
                record = choices[arm]
                record["priority"] = prioritize_warnings(
                    record["deficit"], record["warnings"], bank.limit
                )
        return choices

    out.mkdir()
    choices = choose()
    if choose() != choices or sha(model) != parent:
        raise ValueError("unstable choices")
    frozen = out / "choices.json"
    save(
        frozen,
        {
            "parent": parent,
            "preflight": sha(source / "inputs.json"),
            "choices": choices,
        },
    )
    pin = sha(frozen)
    print("selection frozen", pin, flush=True)
    results = {}
    for arm in folders:
        authorize()
        measure(
            out, arm, folders[arm] / "candidate.gguf", models[arm], {"profile": clean}
        )
        edited = np.load(out / (arm + ".npy"), allow_pickle=False)
        if edited.shape != base.shape:
            raise ValueError("incomplete candidate")
        changed = np.flatnonzero(edited.argmax(axis=1) != winners).tolist()
        actual = margins(edited, winners)
        drift = np.subtract(actual, margins(base, winners))
        result = {
            "changed": changed,
            "max_margin_erosion": float(drift.max()),
            "methods": {},
        }
        methods = ["confidence", "parent_margin", "edit_margin", "warnings"]
        if flexible:
            methods.append("priority")
        for key in methods:
            selected = choices[arm][key]
            if key != "warnings" and len(selected) != bank.limit:
                raise ValueError("unequal budget")
            result["methods"][key] = {
                **coverage(len(clean), selected, changed),
                "positive_margin_erosion": float(np.maximum(0, drift[selected]).sum()),
            }
        result["total_positive_margin_erosion"] = float(np.maximum(0, drift).sum())
        results[arm] = result
    authorize()
    if sha(frozen) != pin or sha(model) != parent:
        raise ValueError("changed selection or parent")
    save(
        out / "report.json",
        {
            "models": models,
            "frozen": pin,
            "count": len(clean),
            "budget": bank.limit,
            "results": results,
        },
    )
    print(results)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
