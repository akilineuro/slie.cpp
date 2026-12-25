"""Bounded behavioral labels for synthetic slicing tasks. Never execute a completion."""
from .slice_checks import parse


_OPERATIONS = ("head","tail","drop","clip")


def _positions(mode,n,k):
    return {"head":(0,k),"tail":(n-k,n),"drop":(k,n),"clip":(0,n-k)}[mode]


def diagnose(mode,step,left,right,line):
    """Describe observed behavior for 0 <= k <= n <= 64.

    Return a fixed label only. No label authorizes training or deployment.
    Equivalent expressions receive the same label on this bounded domain.
    """
    if type(mode) is not str or mode not in _OPERATIONS or type(step) is not int or not 2<=step<=63:
        raise ValueError("expected a supported operation and stride from 2 to 63")
    if type(line) is not bytes or not line.endswith(b"\n") or line.count(b"\n")!=1:
        return "unsupported"
    try:
        apply = parse(left,right,line)
    except ValueError:
        return "unsupported"

    # On a full-length selection, consecutive requested positions differ by
    # the stride. Use one probe to propose alternatives, then check every pair.
    try:
        full = apply(64,64 if mode in ("head","tail") else 0)
    except (ValueError,ZeroDivisionError):
        return "operation_error"
    inferred = full[1]-full[0] if len(full)>=2 else 0
    hypotheses = {(op,stride) for op in _OPERATIONS for stride in (1,step)}
    if 2<=inferred<=63:
        hypotheses.add((mode,inferred))
    exact = True
    only_zero = True
    for n in range(65):
        for k in range(n+1):
            try:
                got = apply(n,k)
            except (ValueError,ZeroDivisionError):
                return "operation_error"
            bounds = {op:_positions(op,n,k) for op in _OPERATIONS}
            if got!=tuple(range(*bounds[mode],step)):
                exact = False
                if k:
                    only_zero = False
            hypotheses = {(op,s) for op,s in hypotheses if got==tuple(range(*bounds[op],s))}
    if exact:
        return "pass"
    if only_zero:
        return "zero_count_only"
    if (mode,1) in hypotheses:
        return "missing_stride"
    if (mode,inferred) in hypotheses:
        return "different_stride"
    if any(s==step for _,s in hypotheses):
        return "different_range"
    if any(s==1 for _,s in hypotheses):
        return "different_range_and_missing_stride"
    return "other"
