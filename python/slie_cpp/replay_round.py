"""Bounded replay accumulation across failed provisional fits on one fixed bank."""
from .divergence_replay import first_divergence


def extend_guards(existing, parent, failed, *, capacity):
    """Return immutable (case, position) guards. Only independently verified losses belong in failed.

    The caller must bind case IDs to the same prompt and parent for every round.
    Repeated failures at a protected position are evidence of a stalled repair.
    """
    if type(capacity) is not int or not 1<=capacity<=65536:
        raise ValueError("invalid capacity")
    def case_id(i):
        return type(i) is int and 0<=i<2**63
    if (type(parent) is not dict or not 1<=len(parent)<=65536 or
            any(not case_id(i) for i in parent) or type(failed) is not dict or
            len(failed)>capacity or any(not case_id(i) or i not in parent for i in failed)):
        raise ValueError("invalid replay bank")
    if type(existing) is not tuple or len(existing)>capacity:
        raise ValueError("invalid existing guards")
    guards = set()
    checked = set()
    for pair in existing:
        if type(pair) is not tuple or len(pair)!=2:
            raise ValueError("invalid guard")
        i,j = pair
        if not case_id(i) or i not in parent or type(j) is not int:
            raise ValueError("invalid guard ID")
        if i not in checked:
            first_divergence(parent[i],[])
            checked.add(i)
        if not 0<=j<len(parent[i]) or pair in guards:
            raise ValueError("invalid guard position")
        guards.add(pair)
    for i,row in failed.items():
        j = first_divergence(parent[i],row)
        if j is None or (i,j) in guards:
            raise ValueError("failure has no new protectable decision")
        guards.add((i,j))
    if len(guards)>capacity:
        raise ValueError("replay capacity exceeded")
    return tuple(sorted(guards))
