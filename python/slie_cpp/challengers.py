"""Bounded constraint generation for competitors exposed by a proposed edit."""

import mlx.core as mx
import numpy as np


def strongest(net, weights, row):
    logits = net.logits(weights, row["x"])
    target = row["target"]
    if not bool(mx.all(mx.isfinite(logits)).item()):
        raise ArithmeticError("nonfinite challenger logits")
    rival = int(
        mx.argmax(mx.where(mx.arange(logits.size) == target, -mx.inf, logits)).item()
    )
    return rival, float((logits[target] - logits[rival]).item())


def refine(
    plan,
    net,
    rows,
    ids,
    current,
    weights_at,
    delta,
    radius,
    jacobian,
    floors,
    deviation,
    direction,
    certificate,
):
    """Retain each exposed competing token while solving at the same linearization."""
    repairs = [(i, r) for i, r in enumerate(rows) if r["repair"]]
    seen = {(i, strongest(net, current, r)[0]) for i, r in repairs}
    cuts = []
    required = []
    rounds = []
    # Bound gradient and solver work. Remaining violations still enter the
    # full-vocabulary loss and the existing acceptance checks.
    for _ in range(3):
        proposed = weights_at(delta + direction)
        added = 0
        for i, row in repairs:
            rival, margin = strongest(net, proposed, row)
            if margin >= 1.5 or (i, rival) in seen:
                continue
            seen.add((i, rival))

            def gap(w, row=row, rival=rival):
                z = net.logits(w, row["x"])
                return z[row["target"]] - z[rival]

            value, grad = mx.value_and_grad(gap)(current)
            vector = mx.concatenate(
                [grad[k].flatten()[index] for k, index in ids.items()]
            )
            mx.eval(value, vector)
            cuts.append(np.asarray(vector))
            required.append(1.5 - float(value.item()))
            added += 1
        if not added:
            break
        rounds.append(added)
        # The final rows are signed equalities preserving guard rival differences.
        direction, certificate = plan.minimum_change(
            [*cuts, *jacobian],
            np.concatenate([required, floors, -deviation]),
            delta,
            radius,
            len(deviation),
        )
    return direction, dict(certificate, challengers=rounds)
