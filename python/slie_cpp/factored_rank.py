"""CPU ranking with a byte budget for retained input and derivative factors."""

import mlx.core as mx

from .gradient_geometry import logit_signature, margin_factors


def partitions(candidates, tokens, limit):
    if type(limit) is not int or limit <= 0 or not candidates or tokens <= 0:
        raise ValueError("invalid factor storage budget")
    groups = []
    used = 0
    for key, w in candidates.items():
        if w.ndim != 2 or w.dtype != mx.float32:
            raise ValueError("expected decoded FP32 matrix")
        cost = tokens * sum(w.shape) * 4
        if cost > limit:
            raise ValueError("factor budget cannot hold one projection across all rows")
        if not groups or used + cost > limit:
            groups.append([])
            used = 0
        groups[-1].append(key)
        used += cost
    return groups


def _moments(parts, rows, key, repairs, guards):
    avg = energy = protected = 0
    for row, part in zip(rows, parts, strict=True):
        x, dy = part[key]
        v = dy.T @ x
        if row["repair"]:
            avg = avg + v / repairs
            energy = energy + v * v / repairs
            mx.eval(avg, energy)
        else:
            protected = protected + v * v / guards
            mx.eval(protected)
    return avg, energy, protected


def statistics(net, rows, repairs, guards, rivals, limit):
    """Recompute factors per group. Never subsample decisions to meet the budget."""
    groups = partitions(net.candidates, sum(len(r["x"]) for r in rows), limit)
    labels = {}
    references = []
    for i, row in enumerate(rows):
        logits = net.logits({}, row["x"])
        references.append(logit_signature(logits, net.w["token_embd.weight"].shape[0]))
        row["winner"] = int(mx.argmax(logits).item())
        if i in rivals:
            choices = rivals[i]
            labels[i] = choices[int(mx.argmax(logits[mx.array(choices)]).item())]
    for keys in groups:
        parts = [
            margin_factors(net, row, keys=keys, rival=labels.get(i), reference=references[i])
            for i, row in enumerate(rows)
        ]
        if sum(a.nbytes for p in parts for pair in p.values() for a in pair) > limit:
            raise ValueError("unexpected factor shapes")
        for key in keys:
            yield key, *_moments(parts, rows, key, repairs, guards), None
        del parts
