"""Read-only planning diagnostics. No candidate scores enter selection."""

from .evaluation.engine import sha
from .planning_guards import stratified
from .profile_inputs import verify_inputs


def check_bank(bank, scope, parent, path, reserved):
    bank.authorize(scope, parent, sha(path))
    verify_inputs(path, parent, bank.prefixes)
    if set(bank.prefixes).intersection(map(tuple, reserved)):
        raise PermissionError("profile overlaps reserved inputs")


def margins(scores, winners):
    """Best rival minus the parent winner, using every possible rival."""
    import numpy as np

    values = np.asarray(scores)
    targets = np.asarray(winners)
    if (
        values.ndim != 2
        or min(values.shape) < 1
        or values.shape[1] < 2
        or targets.shape != (len(values),)
        or targets.dtype.kind not in "iu"
        or targets.min() < 0
        or targets.max() >= values.shape[1]
        or not np.isfinite(values).all()
    ):
        raise ValueError("invalid native logits or winners")
    result = []
    for row, t in zip(values, targets, strict=True):
        copy = row.astype(float)
        current = copy[t]
        copy[t] = -np.inf
        result.append(float(copy.max() - current))
    return result


def forecast(bank, parent_scores, change):
    """Rank forecasted winner deficits within the existing host strata."""
    import numpy as np

    base = np.asarray(parent_scores, dtype=float)
    delta = np.asarray(change, dtype=float)
    if (
        base.ndim != 2
        or base.shape != delta.shape
        or len(base) != len(bank.prefixes)
        or base.shape[1] < 2
    ):
        raise ValueError("incompatible forecast")
    winners = base.argmax(axis=1)
    before = margins(base, winners)
    predicted = base + delta
    risk = margins(predicted, winners)
    return {
        "parent_margin": stratified(before, bank.limit),
        "edit_margin": stratified(risk, bank.limit),
        "warnings": np.flatnonzero(predicted.argmax(axis=1) != winners).tolist(),
        "deficit": risk,
    }


def coverage(count, selected, changed):
    if (
        type(count) is not int
        or count <= 0
        or any(
            type(i) is not int or not 0 <= i < count
            for group in (selected, changed)
            for i in group
        )
        or any(len(set(group)) != len(group) for group in (selected, changed))
    ):
        raise ValueError("invalid guard indices")
    hits = len(set(selected).intersection(changed))
    return {
        "covered": hits,
        "missed": len(changed) - hits,
        "unchanged": len(selected) - hits,
    }


def prioritize_warnings(risk, warnings, limit):
    """Spend scarce slots on forecast flips, then restore slice coverage."""
    ordinary = stratified(risk, limit)
    n = len(risk)
    coverage(n, warnings, [])

    def order(i):
        return (-risk[i], i)

    chosen = sorted(warnings, key=order)[:limit]
    represented = {((i + 1) * limit - 1) // n for i in chosen}
    remaining = [i for j, i in enumerate(ordinary) if j not in represented]
    return sorted(chosen + sorted(remaining, key=order)[: limit - len(chosen)])


def diverse_strata(prefixes, risk, limit):
    """Use novel adjacent token pairs within each risk stratum's input length."""
    control = stratified(risk, limit)
    if len(prefixes)!=len(risk) or any(
        not x or len(x)>4096 or any(type(t) is not int or not 0<=t<2**32 for t in x)
        for x in prefixes
    ):
        raise ValueError("invalid guard prefixes")
    n = len(prefixes)
    seen = set()
    chosen = []
    for j,base in enumerate(control):
        def rank(i):
            x = prefixes[i]
            return len(set(zip(x,x[1:]))-seen),risk[i],-i

        candidates = range(j*n//limit,(j+1)*n//limit)
        index = max((i for i in candidates if len(prefixes[i])==len(prefixes[base])),key=rank)
        x = prefixes[index]
        seen.update(zip(x,x[1:]))
        chosen.append(index)
    return chosen
