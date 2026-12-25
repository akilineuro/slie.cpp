"""Bounded cumulative replay for independently verified offline panels."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Rehearsal:
    versions: int
    acquired: tuple[int,...]
    weakest: tuple[tuple[int,int],...]
    added: tuple[tuple[int,int],...]


def plan_replay(history,margins,existing=(),*,capacity):
    """Cover every historical pass with its weakest current greedy decision.

    The caller binds versions to a fixed panel and verifies current token paths.
    Only current passes can be protected by replay. A lost control needs repair.
    Capacity counts further positions, excluding previously allocated guards.
    """
    if type(capacity) is not int or not 0<=capacity<=65536:
        raise ValueError("invalid capacity")
    if type(margins) is not dict or any(type(i) is not int for i in margins):
        raise ValueError("invalid margin panel")
    controls = set()
    versions = 0
    for bank in history:
        if (type(bank) is not dict or not 1<=len(bank)<=65536 or
                any(type(i) is not int or not 0<=i<2**63 or type(v) is not str or
                    v not in ("pass","wrong","unsupported") for i,v in bank.items())):
            raise ValueError("invalid verdicts")
        passed = {i for i,v in bank.items() if v=="pass"}
        if versions==0:
            keys = set(bank)
            initial = passed
        elif bank.keys()!=keys:
            raise ValueError("panel changed")
        controls.update(passed)
        versions += 1
    if not controls or controls!=passed:
        raise ValueError("missing current controls")
    if controls!=margins.keys():
        raise ValueError("incomplete margin panel")
    weakest = []
    for i in sorted(controls):
        row = margins[i]
        if (type(row) not in (tuple,list) or not 1<=len(row)<=65536 or
                any(type(v) not in (int,float) or not 0<=v<=3.403e38 for v in row)):
            raise ValueError("invalid greedy margins")
        weakest.append((i,min(range(len(row)),key=row.__getitem__)))
    if type(existing) is not tuple or len(existing)>65536:
        raise ValueError("invalid prior guards")
    prior = set()
    for pair in existing:
        if (type(pair) is not tuple or len(pair)!=2 or any(type(i) is not int for i in pair)
                or pair[0] not in controls or not 0<=pair[1]<len(margins[pair[0]]) or pair in prior):
            raise ValueError("invalid prior position")
        prior.add(pair)
    added = tuple(p for p in weakest if p not in prior)
    if len(added)>capacity:
        raise ValueError("insufficient capacity for historical passes")
    return Rehearsal(versions,tuple(sorted(controls-initial)),tuple(weakest),added)
