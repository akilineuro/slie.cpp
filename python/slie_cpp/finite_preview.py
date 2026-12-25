"""Preflight finite edits on approved repairs and complete replay continuations."""

from .guard_audit import compare, scores
from .projection_preview import encode


def assess(base, zero, edit, count):
    if not 0 < count < len(base) or len(base) != len(zero) or len(base) != len(edit):
        raise ValueError("missing repair or replay")

    def replay(records):
        return [[r[:3] for r in row] for row in records[count:]]

    guards = [compare(replay(base), replay(r)) for r in (zero, edit)]
    if guards[0]["passed"]:
        guards.append(compare(replay(zero), replay(edit)))
    changes = []
    gains = losses = 0
    for a, b, c in zip(base[:count], zero[:count], edit[:count], strict=True):
        if (
            not a
            or [r[0] for r in a] != [r[0] for r in b]
            or [r[0] for r in a] != [r[0] for r in c]
        ):
            raise ValueError("misaligned repair")

        def exact(row):
            return all(t == p for t, p, _, _ in row)

        prior = exact(a) or exact(b)
        gains += int(exact(c) and not prior)
        losses += int(prior and not exact(c))
        changes.append(c[0][3] - max(a[0][3], b[0][3]))
    return {
        "opening_changes": changes,
        "gains": gains,
        "losses": losses,
        "guards": guards,
        "supported": all(g["passed"] for g in guards)
        and not losses
        and gains > 0
        and min(changes) > 0,
    }


def preview_step(model, build, key, step, panels):
    """Each panel is (repair sequences, replay sequences) for one context."""
    if (
        len(panels) != 2
        or any(not a or not b for a, b in panels)
        or not len(step)
        or not any(step)
    ):
        raise ValueError("expected two complete panels and a nonzero edit")
    seq = [row for panel in panels for group in panel for row in group]
    if len({tuple(x) for x, _ in seq}) != len(seq):
        raise ValueError("duplicate prompt")
    masks = {key: range(len(step))}
    previews = (None, encode(masks, [0.0] * len(step)), encode(masks, step))
    reports = []
    for serial in (True, False):
        records = [
            scores(model, seq, build, serial=serial, preview=p, margins=True)
            for p in previews
        ]
        start = 0
        for repair, replay in panels:
            end = start + len(repair) + len(replay)
            reports.append(assess(*(x[start:end] for x in records), len(repair)))
            start = end
    return {
        "projection": key if all(r["supported"] for r in reports) else None,
        "reports": reports,
    }
