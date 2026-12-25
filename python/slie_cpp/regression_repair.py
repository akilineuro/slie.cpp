"""Offline debugger helpers. No evaluation-bank labels or layer indices are built in."""

from itertools import zip_longest


def regressions(before, after, grade):
    """Pair matching prompt rows and isolate the first differing token on losses."""
    for i, (a, b) in enumerate(zip(before, after, strict=True)):
        if a["task"] != b["task"]:
            raise ValueError("different tasks in replay")
        if not grade(a) or grade(b):
            continue
        for pos, (target, wrong) in enumerate(zip_longest(a["ids"], b["ids"])):
            if target != wrong:
                if target is None or wrong is None:
                    raise ValueError("missing decision token at stream boundary")
                yield (
                    i,
                    {
                        "task": a["task"],
                        "position": pos,
                        "prefix": a["ids"][:pos],
                        "target": target,
                        "wrong": wrong,
                        "failed_ids": b["ids"],
                    },
                )
                break
        else:
            raise ValueError("score changed with identical tokens")


def select_rollback(delta, grad, required, limit, *, risk=None):
    """Select only strictly helpful first-order reversions, within the step budget."""
    import numpy as np

    if (
        delta.ndim != 1
        or grad.shape != delta.shape
        or limit <= 0
        or not np.isfinite(required)
        or required <= 0
    ):
        raise ValueError("invalid rollback request")
    impact = -delta * grad
    if not np.isfinite(impact).all():
        raise ValueError("nonfinite debugger attribution")
    priority = impact
    if risk is not None:
        if risk.shape != delta.shape or not np.isfinite(risk).all() or np.any(risk < 0):
            raise ValueError("invalid dependency cost")
        # Reject reversions whose strongest predicted harm exceeds their benefit.
        # Accumulate actual predicted target movement, not the discounted priority.
        priority = impact - risk
    n = min(limit, np.count_nonzero(priority > 0))
    if not n:
        return np.empty(0, dtype=int)
    top = np.argpartition(priority, -n)[-n:]
    top = top[np.argsort(-priority[top])]
    return top[: np.searchsorted(np.cumsum(impact[top]), required) + 1]


def attribution(before, omissions):
    """Prefer a real rescue, then a larger improvement at the observed divergence."""
    if not omissions or any(len(rows) != len(before) for rows in omissions.values()):
        raise ValueError("incomplete intervention evidence")
    chosen = []
    for i, old in enumerate(before):
        gains = []
        for group, rows in omissions.items():
            row = rows[i]
            if row["margin"] is None or old["margin"] is None:
                continue
            change = row["margin"] - old["margin"]
            if change > 0:
                gains.append((row["pass"], change, group))
        chosen.append(max(gains)[2] if gains else None)
    return chosen


def repair_step(
    values, scores, goals, gradient, groups, restrictions, limit=5000, *, risks=None
):
    """Union per-example proposals, counting each reverted coordinate only once."""
    import numpy as np

    if (
        not values
        or set(groups) != set(values)
        or not (len(scores) == len(goals) == len(restrictions))
    ):
        raise ValueError("incomplete repair inputs")
    if risks is not None and (
        risks.keys() != values.keys()
        or any(risks[k].shape != v.shape for k, v in values.items())
    ):
        raise ValueError("incomplete dependency map")
    pending = {k: np.zeros(x.shape, dtype=bool) for k, x in values.items()}
    for i, (score, goal, group) in enumerate(
        zip(scores, goals, restrictions, strict=True)
    ):
        if not np.isfinite([score, goal]).all():
            raise ValueError("invalid margin")
        if score >= goal:
            continue
        g = gradient(i)
        keys = [k for k in values if group is None or groups[k] == group]
        if not keys or any(values[k].shape != g[k].shape for k in keys):
            raise ValueError("missing or mismatched gradient")
        flat = np.concatenate([values[k].ravel() for k in keys])
        grads = np.concatenate([g[k].ravel() for k in keys])
        risk = (
            None if risks is None else np.concatenate([risks[k].ravel() for k in keys])
        )
        ids = select_rollback(
            flat, grads, max(0.2, (goal + 0.5 - score) * 0.55), limit, risk=risk
        )
        offset = 0
        for k in keys:
            end = offset + values[k].size
            pending[k].flat[ids[(ids >= offset) & (ids < end)] - offset] = True
            offset = end
    return {k: np.where(pending[k], 0, x) for k, x in values.items()}
