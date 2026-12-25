"""Nonlinear guard diagnostics for the two selected projection matrices."""

import numpy as np


def conflicts(base, first, second, joint):
    """Measure the component of joint margin change absent from either edit alone."""
    values = np.asarray([base, first, second, joint], dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("invalid counterfactual scores")
    base, first, second, joint = values
    mixed = joint - first - second + base
    # Penalize harmful interactions on declining decisions, not helpful synergy.
    harmful = (mixed < -0.01) & (joint < base)
    return mixed, harmful


def constraints(net, rows, ids, current, baseline, margins, jacobian):
    """Differentiate the mixed effect via two single-projection counterfactuals."""
    import mlx.core as mx

    if len(ids) != 2:
        raise ValueError("expected a pair of projection matrices")
    indices = [i for i, r in enumerate(rows) if not r["repair"]]
    values = []
    slopes = []
    for key, index in ids.items():

        def measure(w, row, key=key):
            return net.margin({key: w}, row)

        individual = []
        derivatives = []
        for i in indices:
            val, g = mx.value_and_grad(lambda w, i=i: measure(w, rows[i]))(current[key])
            v = g.flatten()[index]
            mx.eval(val, v)
            individual.append(val.item())
            derivatives.append(np.asarray(v))
        values.append(individual)
        slopes.append(np.stack(derivatives))
    mixed, harm = conflicts(baseline[indices], *values, margins[indices])
    extra = np.asarray(jacobian, dtype=float)[indices] - np.concatenate(slopes, axis=1)
    return (
        extra[harm],
        -mixed[harm],
        {
            "harmful": [indices[i] for i in np.flatnonzero(harm)],
            "worst": float(mixed.min()),
            "first": values[0],
            "second": values[1],
            "mixed": mixed.tolist(),
            "indices": indices,
        },
    )
