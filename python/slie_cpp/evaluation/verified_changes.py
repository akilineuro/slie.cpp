"""Offline classification on public, host-approved exact-line tasks only."""

from dataclasses import dataclass

from .attribution import validate_line


@dataclass(frozen=True)
class LineEvidence:
    """Two host-supplied checks for a task with a unique exact answer."""

    expected: bytes | None
    independent: bytes | None
    unique: bool

    def __post_init__(self):
        if type(self.unique) is not bool:
            raise ValueError("invalid answer contract")
        for key in (self.expected, self.independent):
            if key is not None and (
                type(key) is not bytes
                or not key
                or key.strip(b" ") != key
                or b"\n" in key
                or b"\r" in key
                or len(key) > 65536
            ):
                raise ValueError("invalid exact-line key")


def _line(response, limit):
    ids, pieces, finish, stopped = response
    if type(limit) is not int or not 2 <= limit <= 256 or not ids or not pieces:
        raise ValueError("invalid line capture")
    line = b"".join(pieces).partition(b"\n")[0]
    # Reuse the native event invariants independently of answer correctness.
    validate_line((ids, pieces, finish, line, stopped), limit)
    return line.strip(b" ")


def classify(before, after, evidence, *, limit):
    """Record first changed token separately from correctness. Never infer a release vote."""
    if type(evidence) is not LineEvidence:
        raise TypeError("expected public line evidence")
    left, right = _line(before, limit), _line(after, limit)
    position = next(
        (i for i, (x, y) in enumerate(zip(before[0], after[0])) if x != y), None
    )
    shared = len(before[0]) if position is None else position
    if before[1][:shared] != after[1][:shared] or (
        position is None and before != after
    ):
        raise ValueError("tokenizer or termination drift")
    if not before[3] or not after[3]:
        reason = "incomplete"
    elif not evidence.unique:
        reason = "ambiguous"
    elif evidence.expected is None or evidence.independent is None:
        reason = "missing"
    elif evidence.expected != evidence.independent:
        reason = "disagreement"
    else:
        reason = None
    if reason:
        return {"position": position, "outcome": "unknown", "reason": reason}
    pair = left == evidence.expected, right == evidence.expected
    outcome = {
        (True, False): "loss",
        (False, True): "gain",
        (True, True): "kept",
        (False, False): "both_incorrect",
    }[pair]
    return {"position": position, "outcome": outcome, "reason": None}
