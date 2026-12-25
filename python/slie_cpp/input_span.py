"""Offline finite projection corrections constrained at every protected position."""

import numpy as np


def _constraints(guards, inputs):
    g, x = (np.asarray(a, dtype=np.float64) for a in (guards, inputs))
    if (
        g.ndim != 2
        or x.ndim not in (2, 3)
        or not g.size
        or not x.size
        or g.shape[1] != x.shape[-1]
        or not np.isfinite(g).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("invalid protection inputs")
    if x.ndim == 3:
        # [variant, subject, feature]. Suppress within-subject variation
        # without spending a separate pair of stored vectors per rendering.
        if min(x.shape[:2]) < 2:
            raise ValueError("expected multiple variants and subjects")
        differences = (x[1:] - x[0]).reshape(-1, x.shape[-1])
        g = np.vstack((g, differences))
        x = x[0]
    return g, x


def constrained_factors(guards, inputs, changes, *, budget):
    """Solve G A.T=0 and X A.T=I, then store A and its rounding residual.

    Every row of changes is a desired output delta on the corresponding
    unedited input. For [variant, subject, feature] inputs, changes has one
    row per subject shared across all its variants. A multi-layer edit still
    needs finite end-to-end replay.
    """
    from .factor_plan import check_budget

    check_budget(budget)
    g, x = _constraints(guards, inputs)
    y = np.asarray(changes, dtype=np.float64)
    if y.ndim != 2 or not y.size or not np.isfinite(y).all():
        raise ValueError("expected finite nonempty matrices")
    n, width = x.shape
    rows = y.shape[1]
    cost = 2 * n * (width + rows)
    if g.shape[1] != width or len(y) != n or min(rows, width) < 2 * n or cost > budget:
        raise ValueError("incompatible shapes or factor budget")
    if not np.any(y) or abs(y).max() > np.finfo(np.float32).max:
        raise ValueError("invalid desired changes")
    high, low, stats = protected_inputs(g, x)
    factors = np.concatenate(
        (np.vstack((high, low)), np.tile(y.astype("<f4"), (2, 1))), axis=1
    )
    if not np.isfinite(factors).all() or not np.any(factors[:, width:]):
        raise ArithmeticError("unreliable stored factors")
    return factors, {**stats, "elements": cost}


def protected_inputs(guards, inputs):
    """Construct rounded input directions without consulting transfer rows or outputs."""
    g, x = _constraints(guards, inputs)
    n, width = x.shape
    # Retain even weak guard directions. Repeated prompts may share prefixes.
    _, s, v = np.linalg.svd(g, full_matrices=False)
    q = v[s > np.finfo(float).eps * max(g.shape) * s[0]]
    if width - len(q) < n:
        raise ValueError("insufficient unprotected rank")
    residual = x.copy()
    for _ in range(2):
        residual -= (residual @ q.T) @ q
    u, d, w = np.linalg.svd(residual, full_matrices=False)
    if d[-1] <= 1e-7 * np.linalg.norm(x):
        raise ValueError("dependent or protected inputs")
    a = (u / d) @ w
    high = a.astype("<f4")
    low = (a - high).astype("<f4")
    stored = high.astype(float) + low
    protected = float(abs(g @ stored.T).max())
    miss = float(abs(x @ stored.T - np.eye(n)).max())
    if not np.isfinite(stored).all() or not max(protected, miss) < 1e-9:
        raise ArithmeticError("unreliable stored factors")
    return (
        high,
        low,
        {
            "width": width,
            "protected_rank": len(q),
            "remaining": width - len(q),
            "guard_response": protected,
            "input_error": miss,
            "single_fp32_response": float(abs(g @ high.astype(float).T).max()),
        },
    )


def subject_response(high, low, probes, subject_count):
    """Pool context-major anchor responses. Each probe block covers all subjects in order."""
    a, b, z = (np.asarray(t, dtype=float) for t in (high, low, probes))
    if (
        type(subject_count) is not int
        or subject_count < 2
        or any(t.ndim != 2 or not t.size or not np.isfinite(t).all() for t in (a, b, z))
        or b.shape != a.shape
        or a.shape[1] != z.shape[1]
        or len(a) % subject_count
        or len(z) % subject_count
    ):
        raise ValueError("unaligned subject panels")
    values = ((z @ a.T) + (z @ b.T)).reshape(len(z), -1, subject_count).sum(axis=1)
    rivals = np.abs(values)
    indices = np.arange(len(z))
    labels = indices % subject_count
    correct = values[indices, labels]
    rivals[indices, labels] = 0
    gaps = correct - rivals.sum(axis=1)
    if not np.isfinite(gaps).all():
        raise ArithmeticError("nonfinite subject response")
    return values, gaps
