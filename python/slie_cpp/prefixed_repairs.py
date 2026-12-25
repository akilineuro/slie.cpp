"""Expand only authorized teaching failures, never assessment answers."""

from .guard_audit import scores
from .sequence_targets import _MAX_DECISIONS, _MAX_PREFIX_TOKENS


def expand(model, build, context, rows, openings, authorize):
    """Use the same approved continuations as plain training, including their stop."""
    n = len(context.targets)
    seq = []
    lengths = []
    for i, (plain, prefix, y, known, protected) in enumerate(
        zip(
            context.encoded[1 : n + 1],
            context.encoded[n + 1 :],
            context.targets,
            context.plain_lengths,
            context.protected,
            strict=True,
        )
    ):
        if not 0 <= known <= len(y) or not 0 <= protected <= len(y):
            raise PermissionError("invalid replay lengths")
        if known == len(y) or protected == len(y):
            continue
        if i not in openings or n + i not in openings:
            continue
        # A repair must have a verified failed plain decision in this batch.
        if not any(
            r["repair"]
            and tuple(r["x"]) == plain + y[:known]
            and r["target"] == y[known]
            for r in rows
        ):
            raise PermissionError("unbound plain repair")
        seq.append((list(prefix), list(y)))
        lengths.append(protected)
    if not seq:
        return []
    # ReplayContext already reserved the full expansion. Count remaining suffixes
    # and existing rows again here before sending any new decisions to the child.
    cost = sum(len(r["x"]) for r in rows)
    count = len(rows)
    for (x, y), length in zip(seq, lengths, strict=True):
        count += len(y) - length
        cost += sum(len(x) + j for j in range(length, len(y)))
    if count > _MAX_DECISIONS or cost > _MAX_PREFIX_TOKENS:
        raise PermissionError("paired repair budget exceeded")
    authorize()
    batch = scores(model, seq, build)
    authorize()
    serial = scores(model, seq, build, serial=True)
    authorize()
    seen = {tuple(r["x"]) for r in rows}
    result = []
    for (x, y), length, left, right in zip(seq, lengths, batch, serial, strict=True):
        for j, (target, (a, b, _), (c, d, _)) in enumerate(
            zip(y, left, right, strict=True)
        ):
            if target != a or target != c or (a == b) != (c == d):
                raise PermissionError("unstable prefixed repair role")
            if (j < length and a != b) or (j == length and a == b):
                raise PermissionError("prefixed score disagrees with replay")
            if a == b:
                continue
            prefix = x + y[:j]
            if tuple(prefix) in seen:
                raise PermissionError("overlapping prefixed decision")
            seen.add(tuple(prefix))
            result.append({"x": prefix, "target": target, "repair": True})
    return result
