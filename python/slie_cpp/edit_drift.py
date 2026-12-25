"""Read-only comparisons of two edits on the same projection coordinates."""

import math
import numpy as np


def matched_scales(left, right):
    """Cross directions with both global sizes and both matrix allocations."""
    if not left or left.keys() != right.keys():
        raise ValueError("unmatched projection sets")
    norms = {}
    cosines = {}
    for name in left:
        x, y = (np.asarray(d[name], dtype=np.float64) for d in (left, right))
        if (x.shape != y.shape or x.ndim != 2 or not np.array_equal(x != 0, y != 0)
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("expected finite edits with matched coordinates")
        a, b = float(np.linalg.norm(x)), float(np.linalg.norm(y))
        if min(a, b) <= 0 or not math.isfinite(max(a, b)):
            raise ValueError("invalid edit norm")
        norms[name] = (a, b)
        cosines[name] = float(np.vdot(x, y) / (a*b))
    total = [math.hypot(*(v[i] for v in norms.values())) for i in (0, 1)]
    cases = []
    for direction in (0, 1):
        for size in (0, 1):
            ratio = total[size]/total[direction]
            per_matrix = {k: n[size]/n[direction] for k, n in norms.items()}
            cases.append(("joint", direction, size, dict.fromkeys(norms, ratio)))
            if direction != size:
                cases.append(("allocated", direction, size, per_matrix))
            for key, scale in per_matrix.items():
                cases.append((key, direction, size, {key: scale}))
    return dict(norms=norms, total=total, cosines=cosines), cases


def distribution_drift(reference, candidate):
    """Top-token change and Jensen-Shannon divergence in nats."""
    x, y = (np.asarray(v, dtype=np.float64) for v in (reference, candidate))
    if (x.ndim != 1 or x.size < 2 or x.shape != y.shape
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("expected matching finite logits")
    p, q = np.exp(x - x.max()), np.exp(y - y.max())
    p /= p.sum()
    q /= q.sum()
    m = 0.5*(p+q)
    def relative(a):
        valid = a > 0
        return float(np.sum(a[valid] * np.log(a[valid]/m[valid])))
    js = (relative(p) + relative(q))/2
    if not -1e-12 <= js <= math.log(2)+1e-12:
        raise ArithmeticError("invalid divergence")
    return dict(flip=bool(x.argmax() != y.argmax()), js=max(js, 0.0))


def effects(values):
    """Average the two orders of changing direction and size for each prompt."""
    cells = np.asarray(values, dtype=np.float64)
    if cells.ndim != 3 or cells.shape[:2] != (2, 2) or not cells.shape[2] or not np.isfinite(cells).all():
        raise ValueError("expected paired scores for all four cells")
    directions = cells[1] - cells[0]
    sizes = cells[:, 1] - cells[:, 0]
    return dict(direction=directions.mean(axis=0), size=sizes.mean(axis=0),
                interaction=directions[1]-directions[0], total=cells[1,1]-cells[0,0])
