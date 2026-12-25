"""Read-only directional derivatives for a fixed competitor or guard log odds."""

import math
import numpy as np
import mlx.core as mx
from slie_cpp.internal_debug import log_odds


def objective(logits, target, rival):
    """Independent scalar evaluation in FP64, including all guard alternatives."""
    z = np.array(logits, dtype=np.float64, copy=True)
    if (
        z.ndim != 1
        or len(z) < 2
        or not np.isfinite(z).all()
        or not 0 <= target < len(z)
    ):
        raise ValueError("invalid logits or target")
    if rival is not None:
        if not 0 <= rival < len(z) or target == rival:
            raise ValueError("invalid fixed rival")
        return float(z[target] - z[rival])
    chosen = z[target]
    z[target] = -np.inf
    peak = z.max()
    return float(chosen - peak - math.log(np.exp(z - peak).sum()))


def audit(space, tokens, target, rival, delta, scales):
    """Compare reverse-mode derivatives with actual perturbations in selected coordinates."""
    if not scales or any(not 0 < h <= 1 for h in scales):
        raise ValueError("invalid relative probes")
    base = space.weights
    tangent = space.expand(delta)

    def fn(w):
        z = space.net.logits(w, tokens)
        return log_odds(z, target) if rival is None else z[target] - z[rival]

    def evaluate(w):
        return objective(space.net.logits(w, tokens), target, rival)

    original = evaluate(base)
    value, gradient = mx.value_and_grad(fn)(base)
    mx.eval(value, gradient)
    slopes = {}
    for name, index in space.indices.items():

        def sparse(w):
            return np.asarray(w[name].flatten()[index]).astype(float)

        slopes[name] = float(sparse(gradient) @ sparse(tangent))
    if not np.isfinite(list(slopes.values())).all():
        raise ArithmeticError("nonfinite derivative")
    results = {}
    for group in [*base, None]:
        names = list(base) if group is None else [group]
        slope = sum(slopes[k] for k in names)
        probes = []
        for h in scales:

            def at(step):
                return evaluate({k: base[k] + step * tangent[k] for k in names})

            plus, minus = at(h), at(-h)
            diff = (plus - minus) / (2 * h)
            probes.append(
                dict(
                    scale=h,
                    plus=plus,
                    minus=minus,
                    central=diff,
                    derivative_error=diff - slope,
                    linear_error=plus - original - h * slope,
                )
            )
        results[group or "joint"] = dict(slope=slope, probes=probes)
    return dict(base=original, autodiff_base=float(value.item()), paths=results)
