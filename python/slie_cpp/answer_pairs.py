"""Offline answer comparisons on trusted repair rows only."""


def bind_pairs(rows, pairs, vocab, context):
    if pairs is None:
        return []
    targets = {tuple(r["x"]): r["target"] for r in rows if r["repair"]}
    if not isinstance(pairs, list) or not pairs or len(pairs) != len(targets):
        raise ValueError("one answer pair required per repair")
    for item in pairs:
        if not isinstance(item, dict) or set(item) != {"x", "chosen", "other"}:
            raise ValueError("invalid answer pair")
        x, a, b = item["x"], item["chosen"], item["other"]
        if (
            not all(
                isinstance(s, list)
                and s
                and all(type(t) is int and 0 <= t < vocab for t in s)
                for s in (x, a, b)
            )
            or not 2 <= len(a) == len(b) <= 8
            or len(x) + len(a) > context
            or a[0] == b[0]
            or targets.pop(tuple(x), None) != a[0]
        ):
            raise ValueError("unbound or invalid answer pair")
    return pairs


def log_gap(logits, weights, pair):
    """Log P(chosen | x) - log P(other | x), with separate causal histories."""
    import mlx.core as mx

    x, a, b = pair["x"], pair["chosen"], pair["other"]
    first = logits(weights, x)
    gap = first[a[0]] - first[b[0]]
    for sequence, sign in ((a, 1), (b, -1)):
        for i in range(1, len(sequence)):
            z = logits(weights, x + sequence[:i])
            gap = gap + sign * (z[sequence[i]] - mx.logsumexp(z))
    return gap
