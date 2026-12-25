"""Prioritize offline verification. Unreviewed cases carry no implied verdict."""
from dataclasses import dataclass


@dataclass(frozen=True,slots=True)
class Review:
    divergent: tuple[int,...]
    alerted: tuple[int,...]
    pending: tuple[int,...]

    @property
    def priority(self):
        return self.divergent+self.alerted


def prioritize(parent_pass,matching,alerts):
    """Review all earlier divergences and projected flips among matching passes."""
    def group(ids):
        if (type(ids) not in (tuple,list) or any(type(i) is not int or i<0 for i in ids)
                or len(set(ids))!=len(ids)):
            raise ValueError("case IDs")
        return set(ids)
    before,common,flags = map(group,(parent_pass,matching,alerts))
    if not flags<=common<=before:
        raise ValueError("inconsistent warning cohort")
    return Review(*(tuple(sorted(ids)) for ids in (before-common,flags,common-flags)))
