"""One-token native Q8 diagnostics with explicit cache-hit checks."""

import json
import sys
from pathlib import Path

from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha

from experiments.operator_trial import CONFIRM, HOLDOUT, RETENTION, TRAIN
from experiments.profile_trial import MODEL


def panels():
    return {
        "repair": TRAIN,
        "retention": RETENTION + CONFIRM["retention"],
        "held_out": HOLDOUT + CONFIRM["held_out"],
    }


def capture(path):
    results = {}
    for mode, prefix in [
        ("plain", ""),
        ("catalog", Path("runs/relations-01/prefix.txt").read_text()),
    ]:
        results[mode] = {}
        with Engine(
            path, q8=True, concurrency=1, slots=4096, public_prefix=prefix
        ) as engine:
            resident = engine.stats()["resident"]
            assert resident == (2048 if prefix else 0)
            for k, cases in panels().items():
                rows = []
                for c in cases:
                    key = engine.submit(prefix + c.prefix, 1)
                    for _ in range(256):
                        events = engine.tick()
                        if events:
                            break
                    (event,) = events
                    assert (
                        event.id == key
                        and event.finish
                        and event.cached_tokens == resident
                    )
                    rows.append(event.piece == (" " + c.target).encode())
                results[mode][k] = rows
            print(mode, resident, flush=True)
    return results


def compare(base, path):
    a, b = capture(base), capture(path)
    return {
        mode: {
            k: [list(t) for t in zip(rows, b[mode][k], strict=True)]
            for k, rows in groups.items()
        }
        for mode, groups in a.items()
    }


if __name__ == "__main__":
    path = Path(sys.argv[1])
    data = {
        "parent": sha(MODEL),
        "candidate": sha(path),
        "results": compare(MODEL, path),
    }
    Path(sys.argv[2]).write_text(json.dumps(data, indent=2))
