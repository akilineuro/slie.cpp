"""Paired, per-skill checks for trusted offline evaluators. No prompt storage."""
from dataclasses import dataclass
import re


@dataclass(frozen=True, slots=True)
class Outcome:
    total: int
    kept: int
    gained: int
    lost: int
    unsupported: int


@dataclass(frozen=True, slots=True)
class Review:
    groups: tuple[tuple[str, Outcome], ...]
    insufficient: tuple[str, ...]
    no_gain: tuple[str, ...]

    @property
    def passed(self):
        return bool(self.groups and not self.insufficient and not self.no_gain
                    and not any(row.lost for _,row in self.groups))


def compare(cases, parent, candidate, *, acquire, retain):
    """Check one fixed held-out panel in a single execution configuration.

    cases maps unique integer case IDs to skill names. Both other dicts must
    cover exactly those IDs and contain independently verified verdicts.
    acquire lists skills requiring at least one new pass. Each skill in
    retain needs a positive parent control. Every parent pass in every
    group must survive, even outside retain. A pass is only one input to
    a trusted evaluator. It does not authorize any version change.
    """
    if (type(cases) is not dict or not 1<=len(cases)<=65536 or
            any(type(label) is not str or not re.fullmatch("[a-z][a-z0-9_]{0,63}",label)
                for label in cases.values())):
        raise ValueError("invalid case manifest")
    for bank in (cases,parent,candidate):
        if (type(bank) is not dict or len(bank)!=len(cases)
                or any(type(i) is not int or not 0<=i<2**63 for i in bank)
                or bank.keys()!=cases.keys()):
            raise ValueError("case ID mismatch")
    groups = dict.fromkeys(cases.values())
    for required in (acquire,retain):
        if (type(required) is not tuple or not 1<=len(required)<=len(groups)
                or any(type(label) is not str or label not in groups for label in required)
                or len(set(required))!=len(required)):
            raise ValueError("missing or duplicate required group")
    counts = {label:[0]*5 for label in groups}
    for key,label in cases.items():
        a,b = parent[key],candidate[key]
        if any(type(x) is not str or x not in ("pass","wrong","unsupported") for x in (a,b)):
            raise ValueError("unverified verdict")
        row = counts[label]
        row[0] += 1
        row[1] += a==b=="pass"
        row[2] += a!="pass" and b=="pass"
        row[3] += a=="pass" and b!="pass"
        row[4] += b=="unsupported"
    results = {label:Outcome(*row) for label,row in counts.items()}
    return Review(tuple(results.items()),
                  tuple(k for k in retain if results[k].kept+results[k].lost==0),
                  tuple(k for k in acquire if not results[k].gained))


@dataclass(frozen=True, slots=True)
class CumulativeReview:
    primary_losses: tuple[int, ...]
    supplemental_losses: tuple[int, ...]
    missing_repairs: tuple[int, ...]
    retained_gains: int
    earlier_gains: int

    @property
    def passed(self):
        return not (self.primary_losses or self.supplemental_losses or self.missing_repairs)


def cumulative(ancestor, parent, candidate, *, parent_extra=(), candidate_extra=()):
    """Require recovery of missed ancestor passes and retention of all parent passes.

    Use only aligned, independently graded case IDs. Supplemental IDs are verified
    alternatives on unsupported primary outputs. They prevent unnecessary repairs
    but cannot replace an existing primary pass or satisfy a required primary repair.
    This reports historical retention only. Check transfer on separate prompts.
    """
    if type(ancestor) is not dict or not 1<=len(ancestor)<=65536:
        raise ValueError("invalid ancestor panel")
    for bank in (ancestor,parent,candidate):
        if (type(bank) is not dict or bank.keys()!=ancestor.keys() or
                any(type(k) is not int or not 0<=k<2**63 or type(v) is not str or
                    v not in ("pass","wrong","unsupported") for k,v in bank.items())):
            raise ValueError("invalid cumulative verdicts")
    for bank,ids in ((parent,parent_extra),(candidate,candidate_extra)):
        if (type(ids) is not tuple or len(ids)>len(bank) or
                any(type(i) is not int or bank.get(i)!="unsupported" for i in ids) or
                len(set(ids))!=len(ids)):
            raise ValueError("invalid supplemental verdicts")
    a,p,c = [{k for k,v in bank.items() if v=="pass"} for bank in (ancestor,parent,candidate)]
    extra = set(parent_extra)
    if not p and not extra:
        raise ValueError("missing parent controls")
    return CumulativeReview(tuple(sorted(p-c)),tuple(sorted(extra-c-set(candidate_extra))),
                            tuple(sorted(a-p-extra-c)),len((p-a)&c),len(p-a))


@dataclass(frozen=True, slots=True)
class HistoryReview:
    versions: int
    primary_controls: int
    supplemental_controls: int
    primary_losses: tuple[int, ...]
    supplemental_losses: tuple[int, ...]
    recovered: tuple[int, ...]
    new_passes: tuple[int, ...]

    @property
    def passed(self):
        return not (self.primary_losses or self.supplemental_losses)


def compare_history(history, candidate, *, candidate_extra=()):
    """Compare a single fixed panel with every supplied version, oldest first.

    Stream (verdict_dict, supplemental_ids_tuple) pairs, ending with the direct
    parent. The trusted caller verifies version identity, order and completeness.
    A primary pass at any point requires a primary pass now. A supplemental-only
    pass may be retained by either verifier. Recovery and novel primary passes
    are distinct. Storage is proportional to panel size, regardless of updates.
    """
    if type(candidate) is not dict or not 1<=len(candidate)<=65536:
        raise ValueError("invalid candidate panel")

    def unpack(bank, extra):
        if (type(bank) is not dict or bank.keys()!=candidate.keys() or
                any(type(i) is not int or not 0<=i<2**63 or type(v) is not str
                    or v not in ("pass","wrong","unsupported") for i,v in bank.items())):
            raise ValueError("invalid history panel")
        if (type(extra) is not tuple or len(extra)>len(bank) or
                any(type(i) is not int or bank.get(i)!="unsupported" for i in extra)
                or len(set(extra))!=len(extra)):
            raise ValueError("invalid history supplements")
        return {i for i,v in bank.items() if v=="pass"},set(extra)

    current,additional = unpack(candidate,candidate_extra)
    primary,secondary,parent = set(),set(),set()
    count = 0
    for record in history:
        if type(record) is not tuple or len(record)!=2:
            raise ValueError("expected version verdicts and supplements")
        parent,extra = unpack(*record)
        primary.update(parent)
        secondary.update(extra)
        count += 1
    secondary.difference_update(primary)
    if not primary and not secondary:
        raise ValueError("missing historical controls")
    return HistoryReview(count,len(primary),len(secondary),tuple(sorted(primary-current)),
                         tuple(sorted(secondary-current-additional)),
                         tuple(sorted((primary-parent)&current)),tuple(sorted(current-primary-secondary)))
