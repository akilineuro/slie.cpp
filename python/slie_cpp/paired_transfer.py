"""Paired outcomes for two wordings of the same independently verified task."""
from dataclasses import dataclass
from .retention import compare


@dataclass(frozen=True,slots=True)
class PairReview:
    total: int
    before_both: int
    after_both: int
    gained_both: tuple[int,...]
    lost_both: tuple[int,...]
    gained_cases: tuple[int,...]
    lost_cases: tuple[int,...]
    switched: tuple[int,...]

    @property
    def retained(self):
        return not self.lost_cases


def review(pairs,parent,candidate):
    """Require a disjoint cover. A swap between variants still loses a case.

    Pairs map opaque task IDs to two ordered case IDs. The caller binds those
    IDs to equivalent specifications and grades each generated answer.
    """
    def valid(i):
        return type(i) is int and 0<=i<2**63
    if type(pairs) is not dict or not 1<=len(pairs)<=32768:
        raise ValueError("invalid pair manifest")
    cases = {}
    for task,row in pairs.items():
        if (not valid(task) or type(row) is not tuple or len(row)!=2 or
                any(not valid(i) or i in cases for i in row) or row[0]==row[1]):
            raise ValueError("invalid or overlapping pairs")
        cases.update(zip(row,("first","second")))
    compare(cases,parent,candidate,acquire=("first","second"),retain=("first","second"))
    before = {i for i in cases if parent[i]=="pass"}
    after = {i for i in cases if candidate[i]=="pass"}
    def complete(passed):
        return {i for i,(a,b) in pairs.items() if a in passed and b in passed}
    a,b = complete(before),complete(after)
    gains,losses = after-before,before-after
    swaps = [i for i,(x,y) in pairs.items() if
             (x in gains and y in losses) or (y in gains and x in losses)]
    return PairReview(len(pairs),len(a),len(b),tuple(sorted(b-a)),tuple(sorted(a-b)),
                      tuple(sorted(gains)),tuple(sorted(losses)),tuple(sorted(swaps)))
