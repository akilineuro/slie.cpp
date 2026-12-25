"""Accumulate first divergent positions from trusted, offline, paired evaluations."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Selection:
    positions: tuple[tuple[int,int], ...]
    losses: tuple[int, ...]
    added: tuple[tuple[int,int], ...]

    @property
    def stable(self):
        return not self.losses


def select_positions(parent, candidate, traces, previous=(), *, budget):
    """Select positions for a refit from one frozen parent, using primary passes.

    The caller verifies verdicts, model identities, prompt equality, tokenizer
    and trace completeness. Traces map each lost ID to two token sequences in
    parent, candidate order, including the terminal token if one was emitted.
    Never guess the decision after a truncated sequence. An identical first
    divergence despite protection requires investigation before another refit.
    """
    if type(budget) is not int or not 0<=budget<=65536 or type(previous) is not tuple or len(previous)>budget:
        raise ValueError("invalid replay budget")
    if (type(parent) is not dict or type(candidate) is not dict or type(traces) is not dict
            or not 1<=len(parent)<=65536 or parent.keys()!=candidate.keys()):
        raise ValueError("invalid panel")
    for bank in (parent,candidate):
        if any(type(i) is not int or not 0<=i<2**63 or type(v) is not str
               or v not in ("pass","wrong","unsupported") for i,v in bank.items()):
            raise ValueError("invalid verdict")
    controls = {i for i,v in parent.items() if v=="pass"}
    losses = tuple(sorted(i for i in controls if candidate[i]!="pass"))
    if not controls or traces.keys()!=set(losses) or any(type(i) is not int for i in traces):
        raise ValueError("expected traces for all and only lost controls")
    seen = set()
    for pair in previous:
        if (type(pair) is not tuple or len(pair)!=2 or type(pair[0]) is not int or pair[0] not in controls
                or type(pair[1]) is not int or not 0<=pair[1]<65536 or pair in seen):
            raise ValueError("invalid previous position")
        seen.add(pair)
    if len(previous)+len(losses)>budget:
        raise ValueError("replay budget exceeded")
    added = []
    for i in losses:
        pair = traces[i]
        if type(pair) is not tuple or len(pair)!=2:
            raise ValueError("expected trace pair")
        for row in pair:
            if (type(row) not in (list,tuple) or not 1<=len(row)<=65536
                    or any(type(t) is not int or not 0<=t<2**32 for t in row)):
                raise ValueError("invalid token sequence")
        offset = next((j for j,(a,b) in enumerate(zip(*pair)) if a!=b),None)
        if offset is None or (i,offset) in seen:
            raise ValueError("missing or repeated divergence")
        added.append((i,offset))
    return Selection(tuple(sorted(seen.union(added))),losses,tuple(added))
