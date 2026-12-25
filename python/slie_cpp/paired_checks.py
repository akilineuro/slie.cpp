"""Check contrasting instructions without retaining source text or predictions."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PairReport:
    pairs: int
    before: int
    after: int
    gained: int
    lost: int
    individual_losses: int
    unsupported: int

    @property
    def improved(self):
        return self.gained>0 and self.individual_losses==0


def compare_pairs(pairs,parent,candidate):
    """Pair disjoint integer case IDs in one trusted evaluation panel.

    The caller verifies that each pair requires different behavior. Gains
    require both cases to pass. Every existing individual pass is protected,
    including the successful half of an incomplete pair.
    """
    if type(pairs) is not tuple or not 1<=len(pairs)<=32768:
        raise ValueError("invalid pair manifest")
    ids = set()
    for pair in pairs:
        if type(pair) is not tuple or len(pair)!=2:
            raise ValueError("expected a pair")
        for key in pair:
            if type(key) is not int or not 0<=key<2**63 or key in ids:
                raise ValueError("invalid or duplicate case")
            ids.add(key)
    for bank in (parent,candidate):
        if (type(bank) is not dict or len(bank)!=len(ids) or bank.keys()!=ids
                or any(type(i) is not int or type(v) is not str or v not in ("pass","wrong","unsupported")
                       for i,v in bank.items())):
            raise ValueError("incomplete or invalid verdicts")
    def complete(bank):
        return {a for a,b in pairs if bank[a]==bank[b]=="pass"}
    before,after = complete(parent),complete(candidate)
    return PairReport(len(pairs),len(before),len(after),len(after-before),len(before-after),
                      sum(parent[i]=="pass" and candidate[i]!="pass" for i in ids),
                      sum(candidate[i]=="unsupported" for i in ids))
