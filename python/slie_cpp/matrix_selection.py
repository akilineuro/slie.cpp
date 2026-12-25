"""Offline whole-projection selection from independent gradient measurements."""

import math


def alignment(acquire, validate, guard):
    """Predicted loss reduction under a unit sign step, less absolute guard drift."""
    import numpy as np

    a, b, c = (
        np.asarray(x, dtype=np.float32).reshape(-1) for x in (acquire, validate, guard)
    )
    if (
        not a.size
        or a.shape != b.shape
        or a.shape != c.shape
        or not all(np.isfinite(v).all() for v in (a, b, c))
    ):
        raise ValueError("invalid gradient evidence")
    step = np.sign(a)
    return float(step @ b), abs(float(step @ c))


def choose(costs, evidence, budget):
    """Maximize sum of worst cross-split utilities under the exact scalar budget."""
    if (
        type(budget) is not int
        or budget <= 0
        or not costs
        or costs.keys() != evidence.keys()
        or any(type(n) is not int or n <= 0 for n in costs.values())
    ):
        raise ValueError("invalid projection budget or keys")
    scores = {}
    for key, observations in evidence.items():
        if len(observations) != 4 or any(
            not math.isfinite(x) or not math.isfinite(y) or y < 0
            for x, y in observations
        ):
            raise ValueError("need two finite directions under each of two contexts")
        scores[key] = min(x - y for x, y in observations)
    states = {0: (0.0, ())}
    for key in sorted(costs):
        if scores[key] <= 0:
            continue
        for used, (value, keys) in tuple(states.items()):
            cost = used + costs[key]
            next_value = value + scores[key]
            if cost <= budget and next_value > states.get(cost, (-math.inf, ()))[0]:
                states[cost] = (next_value, (*keys, key))
    size = max(states, key=lambda c: (states[c][0], -c))
    if not size:
        raise ValueError("no eligible direction under budget")
    return {"keys": states[size][1], "parameters": size, "scores": scores}
