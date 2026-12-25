"""Project an optimizer displacement against per-token replay losses offline."""
import numpy as np


def project_step(step, guards):
    delta = np.asarray(step, dtype=np.float64)
    rows = np.asarray(guards, dtype=np.float64)
    if (delta.ndim != 1 or not delta.size or rows.ndim != 2 or not len(rows)
            or rows.shape[1] != delta.size or not np.isfinite(delta).all()
            or not np.isfinite(rows).all()):
        raise ValueError("invalid replay constraints")
    lengths = np.linalg.norm(rows, axis=1)
    if not np.isfinite(lengths).all():
        raise ValueError("invalid gradient norm")
    rows = rows[lengths > 0] / lengths[lengths > 0, None]
    before = rows @ delta
    # Small dual system. Remove the whole local span, including conflicts
    # masked by a favorable average over other positions.
    gram = rows @ rows.T
    weight = np.linalg.pinv(gram, hermitian=True, rcond=1e-12) @ before
    result = delta - rows.T @ weight
    norm = float(np.linalg.norm(delta))
    residual = float(np.linalg.norm(rows @ result))
    if not np.isfinite(result).all() or not np.isfinite(norm + residual) or residual > 1e-5 * norm:
        raise ValueError("unstable replay projection")
    return result, dict(constraints=len(rows), before=float(np.linalg.norm(before)),
                        residual=residual, fraction=float(np.linalg.norm(result))/norm if norm else 0.)
