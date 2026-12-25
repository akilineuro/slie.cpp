"""Compute a single shared delta in private worker scratch. The host owns export."""

import hashlib
import json
import sys
from pathlib import Path

from .evaluation.engine import sha
from .projection_status import rejection_code
from .response_margins import REQUESTED_LEAD


def run(model, build, source, request):
    import mlx.core as mx

    from .internal_debug import load_decoder
    from .suffix_protection import propose

    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != request:
        raise PermissionError("changed projection request")
    spec = json.loads(raw)
    if sha(model) != spec["parent"]:
        raise PermissionError("changed parent")
    mx.set_default_device(mx.cpu)
    net, _ = load_decoder(model, source.parent, build, analysis=True)
    key = spec["projection"]
    if net.candidates[key].size > spec["budget"]:
        raise ValueError("projection exceeds budget")
    try:
        delta, _ = propose(net, key, spec["rows"], lead=REQUESTED_LEAD)
    except ArithmeticError as error:
        return rejection_code(error)
    if sha(model) != spec["parent"]:
        raise PermissionError("changed source")
    path = source.parent / "proposal.bin"
    with path.open("xb") as stream:
        delta.tofile(stream)
    with (source.parent / "receipt.json").open("x") as stream:
        json.dump({"request": request, "delta": sha(path)}, stream)
    return 0


if __name__ == "__main__":
    _, model, build, source, request = sys.argv
    sys.exit(run(Path(model), Path(build), Path(source), request))
