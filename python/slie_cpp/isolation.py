"""Feature overlap and local protected subspace calculations."""

import numpy as np


def shared_inputs(repair, guard):
    """Rank common input columns by geometric mean of normalized gradient energies."""
    a, b = (np.asarray(z, dtype=float) for z in (repair, guard))
    if (
        a.ndim != 1
        or a.shape != b.shape
        or not np.isfinite([a, b]).all()
        or min(a.min(), b.min()) < 0
    ):
        raise ValueError("invalid feature energies")
    a = a / max(a.sum(), 1e-30)
    b = b / max(b.sum(), 1e-30)
    common = np.sqrt(a * b)
    order = np.argsort(-common, kind="stable")
    total = float(common.sum())
    count = (
        int(np.searchsorted(np.cumsum(common[order]), total * 0.5)) + 1 if total else 0
    )
    cols = order[:count]
    return {
        "overlap": total,
        "frozen_columns": cols.tolist(),
        "repair_fraction": float(a[cols].sum()),
        "guard_fraction": float(b[cols].sum()),
        "strongest": [[int(i), float(a[i]), float(b[i])] for i in cols[:10]],
    }


def basis(rows):
    x = np.asarray(rows, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("invalid protection gradients")
    _, s, v = np.linalg.svd(x, full_matrices=False)
    if not len(s) or not s[0] > 0:
        raise ValueError("no measurable protection gradients")
    q = v[s > s[0] * 1e-7]
    if len(q) >= x.shape[1]:
        raise ValueError("no unprotected directions")
    return q


def remove_shared(values, q):
    return values - (values @ q.T) @ q


def project_repairs(jacobian, repair):
    """Remove the current guard span from repair rows, retaining every guard equation."""
    matrix = np.asarray(jacobian, dtype=float)
    mask = np.asarray(repair)
    if (matrix.ndim != 2 or mask.dtype != bool or mask.shape != (len(matrix),)
            or not mask.any() or mask.all() or not np.isfinite(matrix).all()):
        raise ValueError("expected finite repair and guard derivatives")
    q = basis(matrix[~mask])
    raw = matrix[mask]
    clean = remove_shared(raw, q)
    energy = np.sum(raw**2, axis=1)
    remaining = np.sum(clean**2, axis=1)
    if np.any(remaining <= 1e-12 * energy):
        raise ValueError("no independent repair direction")
    result = matrix.copy()
    result[mask] = clean
    return result, dict(rank=len(q), removed_energy=(1 - remaining / energy).tolist())
