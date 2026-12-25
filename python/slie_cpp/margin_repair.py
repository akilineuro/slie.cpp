"""Minimum movement projection under token gap inequalities."""

import numpy as np


def halfspaces(kernel, threshold, *, tol=1e-6, sweeps=1000):
    """Solve the nonnegative dual by exact cyclic coordinate updates."""
    k = np.asarray(kernel, dtype=np.float64)
    b = np.asarray(threshold, dtype=np.float64)
    if (
        b.ndim != 1
        or not b.size
        or k.shape != (len(b), len(b))
        or not np.isfinite(k).all()
        or not np.isfinite(b).all()
        or np.any(k.diagonal() <= 0)
        or not np.allclose(k, k.T)
    ):
        raise ValueError("invalid margin system")
    scale = np.sqrt(k.diagonal())
    unit = k / scale[:, None] / scale[None, :]
    y = np.zeros_like(b)
    slack = -b / scale
    for _ in range(sweeps):
        for j in range(len(b)):
            step = max(-y[j], -slack[j])
            if step:
                y[j] += step
                slack += step * unit[j]
        if np.max(np.abs(np.minimum(y, slack))) < tol:
            break
    result = y / scale
    if np.min(k @ result - b) < -1e-3 or not np.isfinite(result).all():
        raise ValueError("margin constraints did not converge")
    return result


def joint_projection(features, contrasts, required, inverse):
    """Each constraint is contrast[i] @ delta @ feature[i] >= required[i]."""
    x = np.asarray(features, dtype=np.float64)
    v = np.asarray(contrasts, dtype=np.float64)
    if (
        x.ndim != 2
        or v.ndim != 2
        or len(x) != len(v)
        or inverse.shape != (x.shape[1], x.shape[1])
    ):
        raise ValueError("unpaired contrasts")
    basis = x @ inverse
    gram = (basis @ x.T) * (v @ v.T)
    weights = halfspaces(gram, required)
    return ((v.T * weights) @ basis).astype(np.float32)
