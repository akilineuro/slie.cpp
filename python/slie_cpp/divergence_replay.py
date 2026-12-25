"""Replay decisions on verified parent traces after a failed provisional update."""


def first_divergence(parent, candidate):
    """Return the earliest changed parent token, or None for an unchanged prefix.

    A truncated candidate points to the next missing parent token. An extension
    past the parent has no corresponding parent decision to protect.
    """
    for trace in (parent,candidate):
        if (type(trace) not in (tuple,list) or len(trace)>65536 or
                any(type(t) is not int or not 0<=t<2**32 for t in trace)):
            raise ValueError("invalid token sequence")
    if not parent:
        raise ValueError("missing parent decisions")
    return next((j for j,t in enumerate(parent) if j>=len(candidate) or candidate[j]!=t),None)
