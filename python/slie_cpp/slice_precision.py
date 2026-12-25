"""Optional host-side check before admitting synthetic slicing repairs to replay."""
from dataclasses import dataclass

from .slice_checks import parse
from .slice_residual import classify


@dataclass(frozen=True)
class Decision:
    status: str
    # Input length, count, expected indices, common incorrect indices.
    witness: tuple[int, int, tuple, tuple] | None = None


def screen(left, right, current, repair, primary, independent, recheck):
    """Recheck only verified errors with verified repairs.

    The trusted caller must regenerate the same prompt with FP32 KV, pinning
    weights, adapter, backend, greedy decoding and token allowance. This
    function never executes completions or changes model state. Only a
    'candidate' can proceed to the caller's remaining authorization gates.
    """
    def assess(line):
        if type(line) is not bytes or line.count(b"\n") != 1 or not line.endswith(b"\n"):
            return "abstain"
        return classify(left, right, line, repair, primary, independent)

    before = assess(current)
    if before != "train":
        return Decision(before)
    reference = recheck()
    after = assess(reference)
    if after == "keep":
        return Decision("resolved")
    if after != "train":
        return Decision("unconfirmed")
    first = parse(left, right, current)
    second = parse(left, right, reference)
    for n in range(65):
        for k in range(n + 1):
            try:
                observed = first(n, k)
                other = second(n, k)
            except (ValueError, ZeroDivisionError):
                continue
            if observed == other:
                expected = primary(n, k)
                if expected != independent(n, k):
                    raise ValueError("inconsistent specifications")
                if expected != observed:
                    return Decision("candidate", (n, k, expected, observed))
    return Decision("unconfirmed")
