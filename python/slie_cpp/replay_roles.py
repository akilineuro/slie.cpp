"""Offline planning roles for an ordered continuation, including its stop."""


def roles(matches):
    """A correct decision past a mistake is conditional on a supplied prefix."""
    result = []
    reached = True
    for match in matches:
        if type(match) is not bool:
            raise ValueError("expected boolean decisions")
        result.append(("earned" if reached else "conditional") if match else "repair")
        reached = reached and match
    if not result:
        raise ValueError("empty continuation")
    return tuple(result)


def trace_roles(seq, traces):
    result = []
    for (_, expected), trace in zip(seq, traces, strict=True):
        if list(expected) != [t for t, _, _ in trace]:
            raise ValueError("decision target mismatch")
        result.append(roles(t == winner for t, winner, _ in trace))
    if not result:
        raise ValueError("no replay evidence")
    return tuple(result)
