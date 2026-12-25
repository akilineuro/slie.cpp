"""Separate instruction contrast from a shared preference in weighted coordinates."""
import numpy as np


def directions(jacobian):
    """Rows alternate divergent token and sequence. Columns are X-Y on two prompts."""
    j = np.asarray(jacobian, dtype=np.float64)
    if (j.ndim != 3 or j.shape[1] != 2 or not j.shape[0] or j.shape[0] % 2
            or not j.shape[2] or not np.isfinite(j).all()):
        raise ValueError("expected finite paired prompt derivatives")
    signal = ((j[::2, 0] - j[::2, 1]) / 2).mean(axis=0)
    common = j.mean(axis=1)
    lengths = np.linalg.norm(common, axis=1)
    live = lengths > 0
    rows = common[live] / lengths[live, None]
    _, singular, right = np.linalg.svd(rows, full_matrices=False)
    basis = right[singular > 1e-10 * singular.max(initial=0)]
    residual = signal - (signal @ basis.T) @ basis
    norm, remaining = np.linalg.norm(signal), np.linalg.norm(residual)
    if not np.isfinite([norm, remaining]).all() or remaining <= 1e-10 * norm:
        raise ValueError("no independent instruction direction")
    projected = residual / remaining
    if np.max(np.abs(rows @ projected), initial=0.) > 1e-8:
        raise ArithmeticError("unresolved common preference")
    return dict(raw=signal / norm, projected=projected), dict(
        rank=len(basis), original=float(norm), remaining=float(remaining))
