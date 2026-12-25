"""Distinguish changes to a verified first line from text after its delimiter."""


def same_completed_line(winner,rival):
    """The preceding token prefix is identical and contains no line break."""
    if type(winner) is not bytes or type(rival) is not bytes:
        raise ValueError("expected token bytes")
    body,end,_ = winner.partition(b"\n")
    other,stop,_ = rival.partition(b"\n")
    return bool(end and stop and body==other)


def line_margins(gaps,decisions):
    """Remove only a terminal decision with a provably identical first line.

    The caller validates all token identities and excludes stop tokens from
    the comparison, representing an unprinted token by empty bytes.
    """
    if type(gaps) is not dict or type(decisions) is not dict or gaps.keys()!=decisions.keys():
        raise ValueError("decision coverage")
    result = {}
    for i,row in gaps.items():
        pairs = decisions[i]
        if not row or len(pairs)!=len(row):
            raise ValueError("position coverage")
        for j,(winner,rival) in enumerate(pairs):
            same = same_completed_line(winner,rival)
            if j+1<len(row) and b"\n" in winner:
                raise ValueError("tokens after line end")
        # Keep a one-token answer represented even if its runner-up agrees.
        result[i] = row[:-1] if same and len(row)>1 else row[:]
    return result
