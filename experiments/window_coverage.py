"""Freeze parent-only choices, then count covered divergence points on archived edits."""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from slie_cpp.guard_audit import scores
from slie_cpp.guard_coverage import check_bank
from slie_cpp.planning_guards import PlanningBank

from experiments.guard_forecast import ARMS, BUILD, PARENT, ROOT, inputs, read, sha
from experiments.guard_transfer import FOLDERS, MODEL, archive


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)


def freeze(path, models, clean, reserved, model, profile):
    parent = models["A"]
    expected = read(profile.parent / "inputs.json")["clean.npz"]
    if sha(model) != parent or sha(profile) != expected:
        raise ValueError("changed planning sources")
    base = PlanningBank(
        "synthetic",
        parent,
        expected,
        tuple(map(tuple, clean)),
        8,
        time.time() + 1200,
        True,
    )
    bank = replace(base, max_tokens=4, continuation_consent=True)

    def authorize():
        check_bank(bank, "synthetic", parent, profile, reserved)

    traces = bank.trace(model, BUILD, authorize, reserved=reserved)
    seq = [(x, [target for target, _ in t]) for x, t in zip(clean, traces, strict=True)]
    lookup = {
        tuple(x + y[:j]): (i, j) for i, (x, y) in enumerate(seq) for j in range(len(y))
    }
    assert len(lookup) == sum(len(y) for _, y in seq)
    choices = {}
    for label, policy in (("first", base), ("window", bank)):
        guards = policy.decisions(model, BUILD, authorize, reserved=reserved)
        pairs = []
        for row in guards:
            i, j = lookup[tuple(row["x"])]
            assert seq[i][1][j] == row["target"] and j < policy.max_tokens
            pairs.append((i, j))
        assert len(set(pairs)) == bank.limit
        choices[label] = pairs
    authorize()
    if sha(model) != parent:
        raise ValueError("changed parent")
    save(
        path,
        {
            "parent": parent,
            "profile": expected,
            "limit": bank.limit,
            "window": bank.max_tokens,
            "lengths": [len(y) for _, y in seq],
            "choices": choices,
            "models": models,
        },
    )
    print("frozen", path, choices, flush=True)
    return seq, sha(path)


def measure(path, folders, seq, pin):
    if sha(path) != pin:
        raise ValueError("changed choices")
    frozen = read(path)
    choices = {k: set(map(tuple, v)) for k, v in frozen["choices"].items()}
    results = {}
    for name, folder in folders.items():
        model = folder / "candidate.gguf"
        if sha(model) != frozen["models"][name]:
            raise ValueError("changed candidate")
        observed = scores(model, seq, BUILD)
        if sha(model) != frozen["models"][name]:
            raise ValueError("changed candidate")
        flips = {
            (i, j)
            for i, trace in enumerate(observed)
            for j, (target, winner, _) in enumerate(trace)
            if target != winner
        }
        earliest = {
            (i, min(j for k, j in flips if k == i)) for i in {k for k, _ in flips}
        }
        result = {
            "first_changes": sum(j == 0 for _, j in earliest),
            "later_changes": sum(j > 0 for _, j in earliest),
            "all_teacher_forced_changes": len(flips),
        }
        for label, pairs in choices.items():
            result[label] = {
                "first_hits": sum(j == 0 for _, j in pairs & earliest),
                "later_hits": sum(j > 0 for _, j in pairs & earliest),
                "teacher_forced_hits": len(pairs & flips),
            }
        results[name] = result
        print(name, result, flush=True)
    return {"pin": pin, "results": results}


def run(out):
    out.mkdir()
    src = Path("runs/coverage-04")
    models, _, clean, reserved = inputs()
    a = freeze(
        out / "stage.json",
        models,
        clean,
        reserved,
        PARENT,
        src / "predictions/clean.npz",
    )
    models, clean, reserved = archive()
    b = freeze(
        out / "base.json",
        models,
        clean,
        reserved,
        MODEL,
        src / "transfer/predictions/clean.npz",
    )
    stage = measure(out / "stage.json", {arm: ROOT / arm for arm in ARMS}, *a)
    base = measure(out / "base.json", FOLDERS, *b)
    save(out / "report.json", {"stage": stage, "base": base})


if __name__ == "__main__":
    run(Path(sys.argv[1]))
