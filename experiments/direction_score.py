"""Compare first-order full-vocabulary predictions with native checkpoint behavior."""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.direction_panel import panel, read
from experiments.direction_trial import native


def metrics(base, actual, effect, targets=None):
    if (
        base.shape != actual.shape
        or effect.shape != base.shape
        or base.ndim != 2
        or not len(base)
        or base.shape[1] < 3
        or not all(np.isfinite(x).all() for x in (base, actual, effect))
    ):
        raise ValueError("invalid scores")
    index = np.arange(len(base))
    remaining = base.astype(np.float64, copy=True)
    ranked = []
    for _ in range(3):
        chosen = remaining.argmax(axis=1)
        ranked.append(chosen)
        remaining[index, chosen] = -np.inf
    order = np.stack(ranked, axis=1)
    del remaining
    top = order[:, 0]
    winner = actual.argmax(axis=1)
    predicted = (base + effect).argmax(axis=1)
    observed = winner != top
    flagged = predicted != top
    third = observed & (winner != order[:, 1])

    def gaps(matrix):
        scores = matrix[index[:, None], order]
        return scores[:, :1] - scores[:, 1:]

    shift = gaps(actual) - gaps(base)
    estimate = gaps(effect)

    def count(x):
        return int(np.count_nonzero(x))

    result = {
        "n": len(index),
        "changed": count(observed),
        "flagged": count(flagged),
        "caught": count(observed & flagged),
        "exact_winner": count(predicted == winner),
        "third": count(third),
        "third_exact": count(third & (predicted == winner)),
        "mean_abs_shift": float(np.abs(shift).mean()),
        "mae": float(np.abs(shift - estimate).mean()),
        "mean_abs_prediction": float(np.abs(estimate).mean()),
    }
    if targets is not None:
        targets = np.asarray(targets)
        if (
            targets.shape != top.shape
            or targets.dtype.kind not in "iu"
            or targets.min() < 0
            or targets.max() >= base.shape[1]
        ):
            raise ValueError("invalid targets")
        correct = top == targets
        result.update(
            parent_correct=count(correct),
            correct=count(winner == targets),
            losses=count(correct & observed),
            gains=count((~correct) & (winner == targets)),
            losses_flagged=count(correct & observed & flagged),
            false_alarms=count(correct & (~observed) & flagged),
        )
    return result


def score(root, out, arm):
    groups = panel(root)
    ids = read(root / "report.json")["models"]
    base = native(out, "A", groups, ids["A"])
    if arm not in ids:
        ids[arm] = read(out / (arm + ".json"))["model"]
    actual = native(out, arm, groups, ids[arm])
    effect = np.load(out / (arm + ".pred.npy"), mmap_mode="r", allow_pickle=False)
    answers = read(root / "protocol.json")["encoded"]["plain"]
    idx = {}
    targets = {}
    start = 0
    for key, rows in groups.items():
        idx[key] = list(range(start, start + len(rows)))
        if key in answers:
            targets[key] = [x["target"] for x in answers[key]]
        start += len(rows)
    if start != len(base) or base.shape != actual.shape or base.shape != effect.shape:
        raise ValueError("unmatched trial")
    idx["diagnostic"] = [i for k in answers for i in idx[k]]
    targets["diagnostic"] = [i for k in answers for i in targets[k]]
    idx["unrelated"] = [
        i for k in ("code", "language", "geography", "format") for i in idx[k]
    ]
    for task in ("A", "B"):
        keys = [
            k for k in answers if k.startswith(task + "_") and not k.endswith("_train")
        ]
        idx[task + "_transfer"] = [i for k in keys for i in idx[k]]
        targets[task + "_transfer"] = [i for k in keys for i in targets[k]]
    return {
        key: metrics(
            base[i],
            actual[i],
            effect[i],
            np.array(targets[key]) if key in targets else None,
        )
        for key, i in idx.items()
    }


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    for arm in sys.argv[3:]:
        results = score(root, out, arm)
        with (out / (arm + ".score.json")).open("x") as f:
            json.dump(results, f, indent=2, allow_nan=False)
        for key in (
            "diagnostic",
            "calibration",
            "unrelated",
            "A_transfer",
            "B_transfer",
        ):
            print(arm, key, results[key])
