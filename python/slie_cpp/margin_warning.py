"""Offline diagnostic for a single direction of adapter scaling."""
from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class WarningPanel:
    predicted: tuple[int,...]
    low_margin: tuple[int,...]
    positions: tuple[tuple[int,int],...]


def predict(margins,per_mille):
    """Project each common greedy token's margin and flag the first potential flip.

    margins maps case ID to ordered (parent, partial-update) pairs. A linear
    extrapolation is only a heuristic. Changes of rival, normalization and
    prefix can invalidate it. Never use this as a release decision.
    """
    if type(per_mille) is not int or not 1<=per_mille<1000:
        raise ValueError("invalid strength")
    if type(margins) is not dict or not 1<=len(margins)<=65536:
        raise ValueError("invalid panel")
    positions = []
    weakest = []
    for i,row in margins.items():
        if (type(i) is not int or not 0<=i<2**63 or type(row) not in (list,tuple)
                or not 1<=len(row)<=65536):
            raise ValueError("invalid case")
        first = None
        floor = math.inf
        for j,values in enumerate(row):
            if (type(values) not in (list,tuple) or len(values)!=2 or
                    any(type(v) not in (float,int) or not 0<=v<=3.403e38 for v in values)):
                raise ValueError("invalid margin pair")
            before,after = values
            floor = min(floor,before)
            if first is None and before*per_mille+1000*(after-before)<=0:
                first = j
        weakest.append((floor,i))
        if first is not None:
            positions.append((i,first))
    positions.sort()
    control = sorted(i for _,i in sorted(weakest)[:len(positions)])
    return WarningPanel(tuple(i for i,_ in positions),tuple(control),tuple(positions))


def evaluate(ids,flagged,lost):
    """Case-level confusion counts, retaining IDs for review."""
    def unique(values):
        if (type(values) not in (list,tuple) or any(type(i) is not int or not 0<=i<2**63 for i in values)
                or len(set(values))!=len(values)):
            raise ValueError("invalid case IDs")
        return set(values)
    pool,alerts,failures = map(unique,(ids,flagged,lost))
    if not pool or not (alerts|failures)<=pool:
        raise ValueError("unknown case")
    return dict(hits=sorted(alerts&failures),misses=sorted(failures-alerts),
                false_alarms=sorted(alerts-failures),correct_negatives=len(pool-(alerts|failures)))
