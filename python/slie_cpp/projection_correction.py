"""One relinearization of a shared internal proposal, without changing the parent."""

from copy import copy

import numpy as np

from .shared_projection import proposals


def _measure(net, key, step, repairs):
    import mlx.core as mx

    matrix = net.w[key] + mx.array(step)
    margins = []
    correct = []
    for prompt, target, _ in repairs:
        z = np.asarray(net.logits({key: matrix}, prompt))
        if not np.isfinite(z).all():
            raise ArithmeticError("nonfinite repair logits")
        margins.append(float(z[target]) - float(np.max(np.delete(z, target))))
        correct.append(int(z.argmax()) == target)
    return np.array(margins), np.array(correct)


def _protected(net, key, guards, step):
    (node,) = [n for n in net.graph.nodes if n.family and n.tensors[0] == key]
    (source,) = node.inputs
    base = np.asarray(net.w[key])
    realized = (base + step) - base
    drift = []

    def observe(n, x):
        if n.name == source:
            inputs = np.asarray(x[0])
            for change in (step, realized):
                drift.append(float(np.max(np.abs(inputs.astype(float) @ change.T))))

    for prompt in guards:
        net.logits({}, prompt, observe)
    if len(drift) != 2 * len(guards) or not np.isfinite(drift).all():
        raise ArithmeticError("missing guard response")
    return max(drift)


def corrected_proposal(net, key, repairs, guards, *, lead):
    """Keep the first proposal unless one bounded correction improves actual margins."""
    initial, _ = proposals(net, key, repairs, guards, lead=lead)
    return refine(net, key, repairs, guards, initial, lead=lead)


def refine(net, key, repairs, guards, initial, *, lead):
    import mlx.core as mx

    before, correct = _measure(net, key, initial, repairs)
    if before.min() >= lead - 1e-5:
        return initial, "satisfied"
    shifted = copy(net)
    shifted.w = {**net.w, key: net.w[key] + mx.array(initial)}
    shifted.candidates = {**net.candidates, key: shifted.w[key]}
    try:
        correction, _ = proposals(shifted, key, repairs, guards, lead=lead)
    except ArithmeticError:
        return initial, "infeasible"
    if np.linalg.norm(correction) > np.linalg.norm(initial):
        return initial, "radius"
    total = initial + correction
    if not np.isfinite(total).all() or not np.any(total):
        return initial, "invalid"
    if _protected(net, key, guards, total) > 1e-5:
        return initial, "guard"
    after, final = _measure(net, key, total, repairs)
    if (
        np.any(correct & ~final)
        or after.min() <= before.min()
        or np.any(np.minimum(after, lead) < np.minimum(before, lead) - 1e-5)
    ):
        return initial, "regression"
    return total, "corrected"
