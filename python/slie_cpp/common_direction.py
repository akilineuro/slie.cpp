"""CPU-only diagnostic for a common update across two prompt contexts."""

import mlx.core as mx
import numpy as np

from .acquisition import choose_path
from .gradient_geometry import margin_factors


def direction(gradients):
    """Solve a regularized minimum-norm system using direct prompts only."""
    rows = np.array(gradients, dtype=np.float64, copy=True)
    if rows.ndim != 2 or not rows.size or not np.isfinite(rows).all():
        raise ValueError("invalid gradient matrix")
    norms = np.linalg.norm(rows, axis=1)
    if not norms.all():
        return None
    rows /= norms[:, None]
    coefficients = np.linalg.solve(
        rows @ rows.T + 1e-6 * np.eye(len(rows)), np.ones(len(rows))
    )
    result = coefficients @ rows
    if np.min(rows @ result) <= 0:
        return None
    return (result / np.linalg.norm(result)).astype(np.float32)


def projection_rows(net, keys, prompts, answers):
    if (
        len(prompts) != 8
        or len(set(map(tuple, prompts))) != 8
        or len(answers) != 2
        or len(set(answers)) != 2
        or any(set(answers).intersection(x) for x in prompts)
    ):
        raise ValueError("expected distinct prompts without answer tokens")
    for i, tokens in enumerate(prompts):
        row = {"repair": True, "x": tokens, "target": answers[i % 2]}
        for rival in (answers[1 - i % 2], None):
            yield margin_factors(net, row, keys=keys, rival=rival)


def diagnose(net, keys, prompts, answers, *, confirm=False):
    """Direct plain, direct prefixed, alternate plain, alternate prefixed. Two subjects each."""
    if not keys or (confirm and len(keys) != 1):
        raise ValueError("expected eligible keys or one frozen selection")
    with mx.stream(mx.cpu):
        factors = list(projection_rows(net, keys, prompts, answers))
        scores = {}
        for key in keys:

            def grad(row, key=key):
                x, y = row[key]
                return np.asarray(y.T @ x).reshape(-1)

            unit = direction([grad(row) for row in factors[:8]])
            if unit is None:
                scores[key] = None
                continue
            scores[key] = min(float(grad(row) @ unit) for row in factors)
        if not confirm:
            return {"scores": scores, "ranked": choose_path([scores])}
        if unit is None:
            return {"supported": False, "scores": scores, "rows": []}
        change = {key: net.w[key] + mx.array(unit.reshape(net.w[key].shape)) * 0.001}
        rows = []
        for i, tokens in enumerate(prompts):
            a, b = answers[:: 1 if i % 2 == 0 else -1]
            before, after = [np.asarray(net.logits(w, tokens)) for w in ({}, change)]

            def margin(z, a=a):
                return float(z[a] - np.max(np.delete(z, a)))

            rows.append(
                {
                    "pair": float((after[a] - after[b]) - (before[a] - before[b])),
                    "winner": margin(after) - margin(before),
                    "before": int(before.argmax()) == a,
                    "after": int(after.argmax()) == a,
                }
            )
        return {
            "supported": scores[key] > 0
            and all(min(r["pair"], r["winner"]) > 0 for r in rows),
            "scores": scores,
            "rows": rows,
        }
