"""Signed native response to a proposed projection change on approved planning rows."""

import math

from .guard_audit import scores
from .projection_preview import encode


def native_response(model, build, key, step, rows, *, q8, serial=True):
    """Measure both the named rival and the strongest other token at each sign."""
    if type(q8) is not bool or not rows or not len(step) or not any(step):
        raise ValueError("missing sensitivity controls")
    seq = []
    for prompt, target, rival in rows:
        if not prompt or target == rival:
            raise ValueError("invalid contrast")
        seq.extend([(prompt, [target]), (prompt, [rival])])
    results = []
    strongest = []
    ties = 0
    for sign in (0, 1, -1):
        preview = encode({key: range(len(step))}, [sign * float(x) for x in step])
        records = scores(
            model, seq, build, serial=serial, q8=q8, preview=preview, margins=True
        )
        if len(records) != len(seq):
            raise ValueError("incomplete contrasts")
        margins = []
        gaps = []
        for left, right in zip(records[::2], records[1::2], strict=True):
            if left[0][1] != right[0][1]:
                raise ValueError("winner drift")
            pair = right[0][2] - left[0][2]
            gap = left[0][3]
            if gap > pair + 1e-6:
                raise ValueError("inconsistent strongest competitor")
            ties += int(gap == 0)
            margins.append(pair)
            gaps.append(gap)
        results.append(margins)
        strongest.append(gaps)
    paired = signed_response(*results)
    winner = signed_response(*strongest)
    return {
        **paired,
        "pair_supported": paired["supported"],
        "strongest": winner,
        "ties": ties,
        "supported": paired["supported"] and winner["supported"] and not ties,
    }


def signed_response(zero, plus, minus):
    if not zero:
        raise ValueError("empty response")
    forward = []
    reverse = []
    for z, p, m in zip(zero, plus, minus, strict=True):
        if not all(map(math.isfinite, (z, p, m, p - z, z - m))):
            raise ValueError("nonfinite response")
        forward.append(p - z)
        reverse.append(z - m)
    return {
        "zero": zero,
        "forward": forward,
        "reverse": reverse,
        "supported": min(forward + reverse) > 0,
    }
