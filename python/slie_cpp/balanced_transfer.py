"""Offline cross-formulation optimizer for verified binary decisions."""

import math

from .transfer_probe import partners


def margins(logits, labels):
    """Signed preferences. A shared increase in both logits cancels."""
    a, b = labels
    if a == b or len(logits) != 4:
        raise ValueError("expected two different labels and four decisions")
    result = [
        float(z[labels[i % 2]]) - float(z[labels[1 - i % 2]])
        for i, z in enumerate(logits)
    ]
    if not all(map(math.isfinite, result)):
        raise ArithmeticError("invalid contrast")
    return result


def _simplex(v):
    import numpy as np

    ordered = np.sort(v)[::-1]
    threshold = (np.cumsum(ordered) - 1) / np.arange(1, len(v) + 1)
    return np.maximum(v - threshold[ordered > threshold][-1], 0)


def solve(response, energy):
    """Maximize the smallest predicted gain at unit RMS edit norm.

    The dual mixes decision rows on the simplex to minimize the norm of
    their positive part. The dual norm upper bounds the achieved minimum.
    """
    import numpy as np

    a = np.asarray(response, dtype=float)
    e = np.asarray(energy, dtype=float)
    if (
        a.ndim != 2
        or a.shape[0] != 8
        or e.shape != (a.shape[1],)
        or not np.isfinite(a).all()
        or not np.isfinite(e).all()
        or (e < 0).any()
        or not (e > 0).any()
        or a[:, e == 0].any()
    ):
        raise ValueError("invalid transfer geometry")
    root = np.sqrt(e)
    rows = a / np.where(root > 0, root, 1)
    bound = np.linalg.norm(rows, ord=2) ** 2
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError("no measurable transfer")
    p = np.full(8, 1 / 8)
    y = p.copy()
    best = 0.0
    upper = math.inf
    solution = None
    for i in range(1, 8193):
        q = _simplex(y - rows @ np.maximum(y @ rows, 0) / bound)
        y = q + (i - 1) / (i + 2) * (q - p)
        p = q
        w = np.maximum(p @ rows, 0)
        size = np.linalg.norm(w)
        upper = min(upper, size)
        if size == 0:
            break
        gain = (rows @ (w / size)).min()
        if gain > best:
            best = gain
            solution = w / size
        if upper - best <= 1e-5 * upper:
            break
    if solution is None:
        raise ValueError("no strictly improving shared direction found")
    return solution / np.where(root > 0, root, 1), float(best), float(upper)


def check(net, training, guards, target):
    import mlx.core as mx
    import numpy as np

    from .gradient_geometry import dot_by_matrix, factors

    partners(training)
    if (
        not guards
        or not math.isfinite(target)
        or target <= 0
        or any(not x or len(y) != 1 for x, y in guards)
        or {tuple(x) for x, _ in training}.intersection(tuple(x) for x, _ in guards)
    ):
        raise ValueError("invalid control inputs")
    labels = [training[i][1][0] for i in range(2)]
    parts = [
        factors(net, x, t, labels[1 - i % 2]) for i, (x, (t,)) in enumerate(training)
    ]
    names = list(parts[0])
    # Each source step is the average gradient of its two signed margins.
    paired = []
    for i in (0, 2):
        paired.append(
            {
                k: (
                    mx.concatenate([parts[j][k][0] for j in (i, i + 1)]),
                    mx.concatenate([parts[j][k][1] for j in (i, i + 1)]) * 0.5,
                )
                for k in names
            }
        )
    energy = np.stack([dot_by_matrix(g, g) for g in paired])
    response = np.stack([dot_by_matrix(g, p) for g in paired for p in parts])
    average = energy.mean(axis=0)
    best, lower, upper = solve(response, average)
    uniform = np.ones_like(best) / np.sqrt(average.sum())
    radius = target / np.sqrt(average.sum())

    def evaluate(w):
        z = [net.logits(w, x) for x, _ in [*training, *guards]]
        mx.eval(z)
        return margins(z[:4], labels), [
            mx.argmax(v).item() == t
            for v, (_, (t,)) in zip(z, [*training, *guards], strict=True)
        ]

    def apply_step(g, rates):
        w = {
            k: net.w[k] + float(r) * (g[k][1].T @ g[k][0])
            for k, r in zip(names, rates, strict=True)
            if r
        }
        mx.eval(w)
        return evaluate(w)

    base, correct = evaluate({})
    reports = {}
    for name, direction in (("uniform", uniform), ("balanced", best)):
        rates = radius * direction
        trials = []
        for i, g in enumerate(paired):
            after, winners = apply_step(g, rates)
            gains = np.subtract(after, base)
            other = slice(2, 4) if i == 0 else slice(0, 2)
            trials.append(
                {
                    "source": i,
                    "gains": gains.tolist(),
                    "margins": after,
                    "predicted": (response[4 * i : 4 * i + 4] @ rates).tolist(),
                    "norm": float(np.sqrt(energy[i] @ (rates**2))),
                    "weakest_transfer": float(min(gains[other])),
                    "both_preferred": min(after[other]) > 0,
                    "lost": [
                        j
                        for j, (a, b) in enumerate(zip(correct, winners, strict=True))
                        if a and not b
                    ],
                    "correct": winners,
                }
            )
        reports[name] = {
            "trials": trials,
            "rates": dict(zip(names, rates.tolist(), strict=True)),
        }
    if (base, correct) != evaluate({}):
        raise ArithmeticError("parent changed")
    return {
        "baseline": base,
        "correct": correct,
        "radius": float(radius),
        "lower": lower,
        "upper": upper,
        "arms": reports,
    }
