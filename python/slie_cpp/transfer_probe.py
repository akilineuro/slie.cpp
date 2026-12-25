"""Offline finite-step transfer checks on training decisions only."""

import math


def partners(training):
    if (
        len(training) != 4
        or len({tuple(x) for x, _ in training}) != 4
        or any(not x or len(y) != 1 for x, y in training)
    ):
        raise ValueError("expected four distinct single-decision prompts")
    labels = [y[0] for _, y in training]
    if labels[:2] != labels[2:] or labels[0] == labels[1]:
        raise ValueError("expected the same two distinct labels per formulation")
    return [(i, i ^ 2, i ^ 3) for i in range(4)]


def compare(before, after, triple):
    if (
        len(before) != len(after)
        or len(before) <= 4
        or any(
            not math.isfinite(nll) or nll < 0 or type(ok) is not bool
            for nll, ok in [*before, *after]
        )
    ):
        raise ValueError("invalid transfer measurement")
    gains = [before[i][0] - after[i][0] for i in triple]
    losses = sum(a[1] and not b[1] for a, b in zip(before[4:], after[4:], strict=True))
    return {
        "source": triple[0],
        "source_gain": gains[0],
        "partner_gain": gains[1],
        "opposite_gain": gains[2],
        "guard_losses": losses,
        "passed": min(gains[:2]) > 0 and gains[2] >= 0 and losses == 0,
    }


def preference_change(before, after, triple):
    if (
        len(before) != 4
        or len(after) != 4
        or not all(map(math.isfinite, [*before, *after]))
    ):
        raise ValueError("invalid label contrasts")
    _, partner, opposite = triple
    a = after[partner] - before[partner]
    b = after[opposite] - before[opposite]
    return {"partner": a, "opposite": b, "both_improved": min(a, b) > 0}


def probe(net, training, guards, predicted_decrease, *, contrasts=False):
    import mlx.core as mx

    if (
        not math.isfinite(predicted_decrease)
        or predicted_decrease <= 0
        or not guards
        or any(len(y) != 1 or not x for x, y in guards)
        or {tuple(x) for x, _ in training}.intersection(tuple(x) for x, _ in guards)
    ):
        raise ValueError("invalid transfer inputs")
    triples = partners(training)

    def loss(w, x, t):
        logits = net.logits(w, x)
        return mx.logsumexp(logits) - logits[t]

    def measure(w):
        results = []
        gaps = []
        for i, (x, (t,)) in enumerate([*training, *guards]):
            logits = net.logits(w, x)
            if contrasts and i < 4:
                gaps.append((logits[t] - logits[training[i ^ 1][1][0]]).item())
            results.append(
                (
                    (mx.logsumexp(logits) - logits[t]).item(),
                    mx.argmax(logits).item() == t,
                )
            )
        return results, gaps

    def step(i):
        x, (t,) = training[i]
        g = mx.grad(lambda w: loss(w, x, t))(net.candidates)
        mx.eval(g)
        norm2 = mx.sum(mx.stack([mx.sum(v * v) for v in g.values()])).item()
        if not math.isfinite(norm2) or norm2 <= 0:
            raise ArithmeticError("invalid gradient")
        weights = {
            k: net.candidates[k] - (predicted_decrease / norm2) * v
            for k, v in g.items()
        }
        mx.eval(weights)
        return weights

    with mx.stream(mx.cpu):
        before, base_gaps = measure({})
        trials = []
        for triple in triples:
            after, gaps = measure(step(triple[0]))
            trials.append(dict(compare(before, after, triple), after=after))
            if contrasts:
                trials[-1]["contrast"] = preference_change(base_gaps, gaps, triple)
        if (before, base_gaps) != measure({}):
            raise ArithmeticError("reference changed")
    return {
        "baseline": before,
        "trials": trials,
        "passed": all(t["passed"] for t in trials),
    }
