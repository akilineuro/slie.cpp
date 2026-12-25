"""Check joint gain opportunities before comparing an edit to multiple baselines."""


def joint_headroom(references, groups):
    """Count only aligned items missed by every reference at the same level.

    Inputs are paired native score tables with first-token and exact flags
    in frozen prompt order. Return aggregates only. The caller binds the
    checkpoints and exact panel order before using these tables.
    """
    groups = tuple(groups)
    if (not references or not groups or len(set(groups)) != len(groups)
            or any(type(k) is not str or not k for k in groups)):
        raise ValueError("missing or duplicate comparison groups")
    designs = {r["design"] for r in references}
    if len(designs)!=1:
        raise ValueError("different frozen designs")
    counts = {}
    blockers = []
    for group in groups:
        size = None
        for mode in ("plain","cached"):
            tables = [r[mode][group] for r in references]
            if size is None:
                size = len(tables[0])
            if not size or any(len(t)!=size for t in tables):
                raise ValueError("unaligned comparison group")
            if any(len(row)<2 or type(row[0]) is not bool or type(row[1]) is not bool
                   or (row[1] and not row[0]) for table in tables for row in table):
                raise ValueError("invalid grading flags")
            count = {}
            for j,level in enumerate(("first","exact")):
                n = sum(not any(item[j] for item in items) for items in zip(*tables,strict=True))
                count[level] = n
                if not n:
                    blockers.append([group,mode,level,"no_joint_gain_possible"])
            counts.setdefault(group,{})[mode] = count
    return dict(passed=not blockers, opportunities=counts, blockers=blockers)
