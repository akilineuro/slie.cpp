"""Joint last-projection repair from measured hidden states, with no task routing."""


def protected_update(inputs, targets, moves, gaps, *, ridge=1e-3, feature_noise=0.0):
    """Interpolate requested residual shifts while minimizing guard movement.

    Rows are activation vectors. Each protected row is normalized and low
    confidence rows receive extra weight. Ridge keeps unobserved axes bounded.
    feature_noise is the standard deviation of independent mean-zero relative
    perturbations. Their expected quadratic cost is integrated analytically.
    """
    import numpy as np

    a, t, m, g = [
        np.asarray(x, dtype=np.float64) for x in (inputs, targets, moves, gaps)
    ]
    if (
        a.ndim != 2
        or t.ndim != 2
        or m.ndim != 2
        or not a.size
        or not t.size
        or not m.size
        or a.shape[1] != t.shape[1]
        or len(t) != len(m)
        or g.shape != (len(a),)
        or not np.isfinite(ridge)
        or ridge <= 0
        or not np.isfinite(feature_noise)
        or feature_noise < 0
        or not all(np.isfinite(x).all() for x in (a, t, m, g))
    ):
        raise ValueError("invalid repair geometry")
    an = np.linalg.norm(a, axis=1)
    tn = np.linalg.norm(t, axis=1)
    if np.any(an == 0) or np.any(tn == 0):
        raise ValueError("empty activation")
    a = a * ((1 + 99 * np.exp(-np.maximum(g, 0))) / an)[:, None]
    t = t / tn[:, None]
    gram = a.T @ a
    # E[(a + a * noise)^T (a + a * noise)] adds only diagonal terms.
    diagonal = gram.diagonal().copy()
    gram.flat[:: len(gram) + 1] += ridge + feature_noise**2 * diagonal
    basis = np.linalg.solve(gram, t.T)
    coupling = t @ basis
    if np.linalg.cond(coupling) > 1e10:
        raise ValueError("dependent repair constraints")
    delta = (basis @ np.linalg.solve(coupling, m / tn[:, None])).T
    if not np.isfinite(delta).all() or not np.allclose(targets @ delta.T, m, atol=1e-5):
        raise ValueError("infeasible projection")
    return delta.astype(np.float32)


def output_metric(token_rows, counts, *, scale=8.0):
    """Penalize movement along common output rows in the protected answers."""
    import numpy as np

    rows = np.asarray(token_rows, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    if (
        rows.ndim != 2
        or not rows.size
        or counts.shape != (len(rows),)
        or not np.all(np.isfinite(rows))
        or not np.all(np.isfinite(counts))
        or np.any(counts < 0)
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("invalid token exposure")
    norms = np.linalg.norm(rows, axis=1)
    if np.any(norms == 0):
        raise ValueError("zero output row")
    weighted = rows * (np.sqrt(counts / scale) / norms)[:, None]
    return np.linalg.inv(np.eye(rows.shape[1]) + weighted.T @ weighted)


def margin_direction(differences, metric):
    """Unit gap response minimizing the fitted output cost, with a norm cap."""
    import numpy as np

    raw = np.asarray(differences, dtype=np.float64)
    if raw.ndim != 2 or metric.shape != (raw.shape[1], raw.shape[1]):
        raise ValueError("dimension mismatch")
    adjusted = raw @ metric
    response = np.sum(raw * adjusted, axis=1, keepdims=True)
    if not np.isfinite(response).all() or np.any(response <= 0):
        raise ValueError("invalid direction")
    adjusted /= response
    direct = raw / np.sum(raw**2, axis=1, keepdims=True)
    # Orthogonal component can be limited without changing the unit response.
    extra = adjusted - direct
    factor = np.minimum(
        1.0,
        np.sqrt(3.0)
        * np.linalg.norm(direct, axis=1)
        / np.maximum(np.linalg.norm(extra, axis=1), 1e-16),
    )
    return (direct + factor[:, None] * extra).astype(np.float32)
