"""Closed-input subprocess for authorized Q8 output edits."""
import hashlib
import json
import sys
from pathlib import Path

from .evaluation.engine import sha
from .training_scratch import NO_IMPROVEMENT


GUARD_CHANGE = 43


def decisions(rows):
    train, anchors = [], []
    for row in rows:
        if row["repair"] is True and "guard" not in row:
            train.append((row["x"], row["target"]))
        elif row["repair"] is False and row.get("guard") in ("confidence", "profile"):
            anchors.append(row["x"])
        else:
            raise ValueError("unknown row role")
    if not train or not anchors or len(train) * len({t for _, t in train}) > 1024:
        raise ValueError("unsupported row plan")
    return train, anchors


def run(model, build, source, request):
    from .row_learning import fit
    from .row_margins import GuardChange

    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != request:
        raise PermissionError("row request changed")
    spec = json.loads(raw)
    if sha(model) != spec["parent"]:
        raise PermissionError("row parent changed")
    train, anchors = decisions(spec["rows"])
    path = source.parent / "candidate.gguf"
    try:
        targets = [row["target"] for row in spec["rows"] if not row["repair"]]
        result = fit(model, build, train, anchors, path, guard_targets=targets)
    except GuardChange:
        return GUARD_CHANGE
    except ArithmeticError:
        return NO_IMPROVEMENT
    if result["recovered"] != len(train):
        return NO_IMPROVEMENT
    receipt = dict(request=request, candidate=sha(path))
    with (source.parent / "receipt.json").open("x") as stream:
        json.dump(receipt, stream)
    return 0


if __name__ == "__main__":
    _, model, build, source, request = sys.argv
    sys.exit(run(Path(model), Path(build), Path(source), request))
