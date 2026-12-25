"""Run the read-only numerical planner in the training interpreter."""

import hashlib
import json
import sys
from pathlib import Path

from .evaluation.checkpoint import canonical
from .evaluation.engine import sha
from .projection_planning import plan_projection


def run(model, build, root, payload):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    spec = json.loads(payload)
    if sha(model) != spec["parent"]:
        raise PermissionError("wrong acquisition parent")
    report = plan_projection(model, build, root, spec["budget"], *spec["panels"])
    if sha(model) != spec["parent"]:
        raise PermissionError("changed acquisition parent")
    return canonical(
        {
            "request": hashlib.sha256(payload).hexdigest(),
            "projection": report["projection"],
            "reason": report["reason"],
        }
    )


if __name__ == "__main__":
    sys.stdout.buffer.write(run(*map(Path, sys.argv[1:]), sys.stdin.buffer.read()))
