"""Paired read-only evidence about removing part of a weight update."""


def compare_scope(parent, joint, isolated, controls):
    """Require the same gains and fewer affected prompts without moving the harm.

    Rows must be aligned in the host's frozen order. Changed next tokens measure
    drift only. This diagnostic cannot approve a candidate for deployment.
    """
    if type(controls) is not int or controls <= 0:
        raise ValueError("invalid control count")
    report = {}
    length = None
    for mode in ("plain", "cached"):
        correct, changes = [], []
        for run in (parent, joint, isolated):
            row = run[mode]
            hits, changed = row["correct"], row["changed"]
            if length is None:
                length = len(hits)
            if (type(hits) is not list or not length or len(hits) != length
                    or any(type(hit) is not bool for hit in hits)
                    or type(changed) is not list
                    or any(type(i) is not int or not 0 <= i < controls for i in changed)
                    or len(set(changed)) != len(changed)):
                raise ValueError("invalid scope evidence")
            correct.append({i for i, ok in enumerate(hits) if ok})
            changes.append(set(changed))
        base, full, part = correct
        original, both, one = changes
        if original:
            raise ValueError("reference cannot drift from itself")
        gains = full - base
        report[mode] = dict(
            gains=sorted(gains), missing=sorted(gains - part),
            lost=sorted(base - part), additional=sorted(part - base - full),
            restored_controls=sorted(both - one), new_changes=sorted(one - both),
            dominates=bool(gains and base | full <= part and one < both),
        )
    return report
