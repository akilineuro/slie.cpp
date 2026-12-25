"""Compare predicted margin floors with all native rivals and report any failures."""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.decision_constraints import competitors
from experiments.direction_panel import panel, read
from experiments.direction_trial import native


def inspect_row(parent, original_effect, effect, actual):
    winner, rivals, gaps = competitors(parent, original_effect)
    if (
        actual.shape != parent.shape
        or effect.shape != parent.shape
        or not np.isfinite([effect, actual]).all()
    ):
        raise ValueError("invalid observed logits")
    initial = parent[winner].astype(float) - parent
    forecast = initial + effect[winner].astype(float) - effect
    final = actual[winner].astype(float) - actual
    guarded = np.zeros(len(parent), bool)
    guarded[rivals] = True
    outside = ~guarded
    outside[winner] = False
    new = int(np.argmax(actual))
    third = new != winner and new != rivals[0]
    return {
        "constraints": len(rivals),
        "predicted_floor_misses": int(np.sum(forecast[rivals] < 0.5 * gaps - 1e-4)),
        "observed_floor_misses": int(np.sum(final[rivals] < 0.5 * gaps - 1e-4)),
        "outside_floor_misses": int(
            np.sum(final[outside] < 0.5 * initial[outside] - 1e-4)
        ),
        "outside_predicted_misses": int(
            np.sum(forecast[outside] < 0.5 * initial[outside] - 1e-4)
        ),
        "predicted_flip": int(np.argmax(parent + effect) != winner),
        "actual_flip": int(new != winner),
        "outside_flip": int(outside[new]),
        "third_flip": int(third),
        "worst_margin_error": float(np.max(np.abs(final[rivals] - forecast[rivals]))),
    }


def inspect(root, out, arm):
    groups = panel(root)
    ids = read(root / "report.json")["models"]
    label = arm + "-decision"
    parent = native(out, "A", groups, ids["A"])
    model = read(out / (label + ".json"))["model"]
    actual = native(out, label, groups, model)
    original = np.load(out / (arm + ".pred.npy"), mmap_mode="r", allow_pickle=False)
    delta = np.load(out / (label + ".pred.npy"), mmap_mode="r", allow_pickle=False)
    if (
        next(iter(groups)) != "calibration"
        or not parent.shape == original.shape == delta.shape == actual.shape
    ):
        raise ValueError("unmatched predictions")
    audit = [
        inspect_row(parent[i], original[i], delta[i], actual[i])
        for i in range(len(groups["calibration"]))
    ]
    report = {
        k: (max if k == "worst_margin_error" else sum)(row[k] for row in audit)
        for k in audit[0]
    }
    if report["constraints"] != read(out / label / "projection.json")["constraints"]:
        raise ValueError("different constraint set")
    return {
        "model": model,
        "parent": ids["A"],
        "count": len(audit),
        "measurements": report,
    }


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    for arm in ("protected", "ordinary"):
        summary = inspect(root, out, arm)
        with (out / (arm + "-decision.audit.json")).open("x") as f:
            json.dump(summary, f, indent=2)
        print(arm, summary["measurements"])
