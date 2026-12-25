"""Attribute missing primary passes to the transition following their last success."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LossHistory:
    # Each group refers to the transition from that ancestor to its successor.
    by_transition: tuple[tuple[int, ...], ...]
    recovered: tuple[int, ...]
    novel: tuple[int, ...]


def attribute_losses(comparisons, history):
    """Reconcile oldest-first paired comparisons to one candidate with a history review.

    Each comparison is a pair (lost IDs, gained IDs) under the primary verifier.
    The caller binds each comparison to the same candidate, panel and ordered
    ancestors. Supplemental-only passes are outside this diagnostic. This does
    not change release criteria.
    """
    if history.versions<1 or history.supplemental_controls:
        raise ValueError("expected primary-only history")

    def checked(values):
        if type(values) not in (list, tuple) or len(values)>65536 or any(
                type(i) is not int or not 0<=i<2**63 for i in values):
            raise ValueError("invalid case IDs")
        ids = set(values)
        if len(values)!=len(ids):
            raise ValueError("duplicate case ID")
        return ids

    last = {}
    gained = set()
    novel = None
    count = 0
    for lost_ids, gained_ids in comparisons:
        if count>=history.versions:
            raise ValueError("too many comparisons")
        lost, current = checked(lost_ids), checked(gained_ids)
        last.update(dict.fromkeys(lost,count))
        gained.update(current)
        if len(last)+len(gained)>65536 or not gained.isdisjoint(last):
            raise ValueError("inconsistent candidate panel")
        novel = current if novel is None else novel & current
        count += 1
    if count!=history.versions:
        raise ValueError("missing comparisons")
    recovered = current-novel
    if (set(last)!=checked(history.primary_losses) or novel!=checked(history.new_passes)
            or recovered!=checked(history.recovered) or len(last)+len(gained-novel)>history.primary_controls):
        raise ValueError("history disagreement")
    groups = [[] for _ in range(count)]
    for i in sorted(last):
        groups[last[i]].append(i)
    return LossHistory(tuple(map(tuple,groups)),tuple(sorted(recovered)),tuple(sorted(novel)))
