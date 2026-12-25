"""Deterministic bounded sampling from an already verified calibration bank."""
from dataclasses import dataclass
from hashlib import sha256


@dataclass(frozen=True,slots=True)
class ReplayPair:
    balanced: tuple[int,...]
    uniform: tuple[int,...]
    unrepresented: tuple[str,...]


def select_groups(groups,eligible,*,capacity):
    """Select one verified case per group and an equal-sized unstratified control.

    Input IDs name cases within one immutable synthetic panel. The caller verifies
    membership and eligibility against the original traces before fitting.
    """
    if type(groups) is not dict or not 1<=len(groups)<=65536 or any(
            type(i) is not int or not 0<=i<2**63 or type(g) is not str or
            not 1<=len(g)<=128 for i,g in groups.items()):
        raise ValueError("invalid group manifest")
    if (type(eligible) not in (list,tuple) or not 1<=len(eligible)<=len(groups)
            or any(type(i) is not int or i not in groups for i in eligible)
            or len(set(eligible))!=len(eligible)):
        raise ValueError("invalid verified IDs")
    if type(capacity) is not int or not 1<=capacity<=65536:
        raise ValueError("invalid replay capacity")
    order = sorted(eligible,key=lambda i:(sha256(f"balanced-01/{i}".encode()).digest(),i))
    by_group = {}
    for i in order:
        by_group.setdefault(groups[i],i)
    if len(by_group)>capacity:
        raise ValueError("insufficient capacity for represented groups")
    return ReplayPair(tuple(sorted(by_group.values())),tuple(sorted(order[:len(by_group)])),
                      tuple(sorted(set(groups.values())-by_group.keys())))
