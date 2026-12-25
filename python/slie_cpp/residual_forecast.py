"""Apply the actual output normalization and vocabulary projection to a residual tangent."""

import math
import mlx.core as mx
import numpy as np


def residual_tangent(space, tokens, tangent):
    net = space.net
    norm, head = net.graph.nodes[-2:]
    if (
        norm.op != "rms"
        or head.op != "last_linear"
        or head.inputs != (norm.name,)
        or len(norm.inputs) != 1
        or len(norm.tensors) != 1
        or len(head.tensors) not in (1, 2)
        or set(space.weights).intersection(norm.tensors + head.tensors)
        or list(tangent) != list(space.weights)
    ):
        raise ValueError("requires a fixed RMS and linear output head")

    def fn(*params):
        captured = []

        def observe(node, value):
            if node.name == norm.inputs[0]:
                captured.append(value[0, -1])

        net.logits(dict(zip(space.weights, params, strict=True)), tokens, observe)
        (residual,) = captured
        return residual

    with mx.stream(mx.cpu):
        (base,), (slope,) = mx.jvp(
            fn, list(space.weights.values()), list(tangent.values())
        )
        mx.eval(base, slope)
    return base, slope


def forecast(net, base, slope, scale):
    if not math.isfinite(scale) or base.ndim != 1 or base.shape != slope.shape:
        raise ValueError("invalid residual forecast")
    norm, head = net.graph.nodes[-2:]
    with mx.stream(mx.cpu):
        normalized = mx.fast.rms_norm(
            base + scale * slope, net.w[norm.tensors[0]], net.eps
        )
        z = net.w[head.tensors[0]] @ normalized
        if len(head.tensors) == 2:
            z = z + net.w[head.tensors[1]]
        mx.eval(z)
        return z


def repair_plane(net, weights, indices, tokens, point, target, rival, goal):
    """Necessary linear condition at a trial residual for a fixed positive RMS margin.

    The supporting plane underestimates the RMS at every residual. Only the
    upstream mapping from weights to the residual is linearized here.
    """
    norm, head = net.graph.nodes[-2:]
    if not math.isfinite(goal) or target == rival or point.ndim != 1:
        raise ValueError("invalid margin request")
    width = point.size
    with mx.stream(mx.cpu):
        if len(head.tensors) == 2:
            bias = net.w[head.tensors[1]]
            goal -= float((bias[target] - bias[rival]).item())
        if goal <= 0:
            raise ValueError("need positive bias-adjusted margin")
        matrix = net.w[head.tensors[0]]
        contrast = (matrix[target] - matrix[rival]) * net.w[norm.tensors[0]]
        rms = mx.sqrt(mx.mean(point * point) + net.eps)
        normal = contrast - (goal / width) * point / rms
        offset = goal * net.eps / rms

        def gap(w):
            values = []

            def observe(node, x):
                if node.name == norm.inputs[0]:
                    values.append(mx.sum(x[0, -1] * normal) - offset)

            net.logits(w, tokens, observe)
            (value,) = values
            return value

        value, grad = mx.value_and_grad(gap)(weights)
        vector = mx.concatenate([grad[k].flatten()[i] for k, i in indices.items()])
        mx.eval(vector, value)
    return np.asarray(vector), -float(value.item())


def refine_normalized(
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
    """Bounded offline refinement. Existing guards and rival equalities remain."""
    from types import SimpleNamespace

    space = SimpleNamespace(net=net, weights=current)
    cuts = []
    required = []
    rounds = []
    for _ in range(3):
        trial = weights_at(delta + direction)
        tangent = {k: trial[k] - v for k, v in current.items()}
        added = 0
        for row in rows:
            if not row["repair"]:
                continue
            base, slope = residual_tangent(space, row["x"], tangent)
            z = forecast(net, base, slope, 1.0)
            target = row["target"]
            rival = int(
                mx.argmax(mx.where(mx.arange(z.size) == target, -mx.inf, z)).item()
            )
            if not bool(mx.all(mx.isfinite(z)).item()):
                raise ArithmeticError("nonfinite residual forecast")
            if float((z[target] - z[rival]).item()) >= 1.5 - 1e-4:
                continue
            vector, bound = repair_plane(
                net, current, ids, row["x"], base + slope, target, rival, 1.5
            )
            cuts.append(vector)
            required.append(bound)
            added += 1
        if not added:
            break
        rounds.append(added)
        direction, certificate = plan.minimum_change(
            [*cuts, *jacobian],
            np.concatenate([required, floors, -deviation]),
            delta,
            radius,
            len(deviation),
        )
    return direction, dict(certificate, normalization_cuts=rounds)
