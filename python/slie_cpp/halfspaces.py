"""Euclidean projection onto linear floors and equalities (Hildreth's method)."""

import numpy as np


def project_rows(origin, rows, bounds, equalities=0):
    """Last equalities rows have unrestricted dual variables."""
    v, rows, bounds = (np.asarray(x, dtype=float) for x in (origin, rows, bounds))
    if (
        v.ndim != 1
        or not v.size
        or rows.ndim != 2
        or not len(rows)
        or rows.shape[1] != v.size
        or bounds.shape != (len(rows),)
        or type(equalities) is not int
        or not 0 <= equalities <= len(rows)
        or not all(np.isfinite(x).all() for x in (v, rows, bounds))
    ):
        raise ValueError("invalid projection constraints")
    eq = np.arange(len(rows)) >= len(rows) - equalities
    lengths = np.linalg.norm(rows, axis=1)
    if not np.isfinite(lengths).all():
        raise ValueError("invalid gradient magnitude")
    usable = lengths > 0
    if np.any(~usable & ((bounds > 0) | (eq & (bounds != 0)))):
        raise ArithmeticError("infeasible flat gradient")
    a = rows[usable] / lengths[usable, None]
    fixed = eq[usable]
    gram = a @ a.T
    deficit = bounds[usable] / lengths[usable] - a @ v
    dual, tol, sweep = solve_dual(gram, deficit, fixed, np.linalg.norm(v))
    result = v + a.T @ dual
    clearance = rows @ result - bounds
    error = np.where(eq, abs(clearance), -clearance)
    if not np.isfinite(clearance).all() or np.any(error > 2 * tol * lengths):
        raise ArithmeticError("invalid projected margins")
    return result, dict(
        constraints=len(rows),
        active=int(np.count_nonzero(dual)),
        initial_violations=int(np.sum(np.where(fixed, deficit != 0, deficit > 0))),
        sweeps=sweep,
        min_clearance=float(clearance.min()),
    )


def solve_dual(gram, deficit, fixed, origin_norm):
    """Shared solver for dense and streamed normalized constraint rows."""
    dual = np.zeros(len(deficit))
    scale = max(
        origin_norm, np.max(np.where(fixed, abs(deficit), deficit), initial=0)
    )
    if not np.isfinite(scale) or not np.isfinite(deficit).all():
        raise ArithmeticError("invalid normalized constraints")
    tol = 1e-10 * scale
    for sweep in range(1, 10001):
        for i in range(len(deficit)):
            new = dual[i] + (deficit[i] - gram[i] @ dual) / gram[i, i]
            dual[i] = new if fixed[i] else max(0.0, new)
        slack = gram @ dual - deficit
        if np.all(slack >= -tol) and np.all(slack[fixed | (dual > 0)] <= tol):
            break
    else:
        raise ArithmeticError("projection did not converge or constraints infeasible")
    return dual, tol, sweep
