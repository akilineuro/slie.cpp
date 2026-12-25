"""Per-projection gradient comparisons without materializing every weight gradient."""

from hashlib import sha256

import mlx.core as mx
import numpy as np


def factors(net, tokens, target, rival, *, verify_logits=False):
    """Return (linear input, output gradient) pairs. The weight gradient is dy.T @ x."""
    with mx.stream(mx.cpu):
        return _factors(net, tokens, target, rival, verify_logits)


def logit_signature(logits, vocab):
    """Check the entire CPU output without retaining a vocabulary vector per row."""
    values = np.asarray(logits)
    if values.shape != (vocab,) or not np.isfinite(values).all():
        raise ArithmeticError("invalid projection reference")
    return values.dtype.str, sha256(values.tobytes()).digest()


def margin_factors(net, row, *, keys=None, rival=None, reference=None):
    """Factor the optimizer's repair margin or tagged confidence objective."""
    from .internal_debug import log_odds

    target = row["target"]
    if rival is not None:
        if row["repair"] is not True or "guard" in row:
            raise ValueError("only repairs support a comparison label")
        with mx.stream(mx.cpu):
            return _factors(net, row["x"], target, rival, True, keys=keys, reference=reference)
    if row["repair"] is True and "guard" not in row:
        def objective(z):
            return z[target] - mx.max(mx.where(mx.arange(z.size) == target, -mx.inf, z))
    elif row["repair"] is False and row.get("guard") in ("confidence", "profile"):
        def objective(z):
            return log_odds(z, target)
    else:
        raise ValueError("unsupported margin row")
    with mx.stream(mx.cpu):
        return _factors(net, row["x"], target, None, True, objective, keys=keys, reference=reference)


def _factors(net, tokens, target, rival, verify_logits=False, objective=None, *, keys=None, reference=None):
    vocab = net.w["token_embd.weight"].shape[0]
    if (
        not tokens
        or len(tokens) > net.context
        or target == rival
        or any(
            type(i) is not int or not 0 <= i < vocab for i in [*tokens, target] + ([rival] if objective is None else [])
        )
    ):
        raise ValueError("invalid contrast")
    nodes = [n for n in net.graph.nodes if n.family]
    if keys is not None:
        nodes = [n for n in nodes if n.tensors[0] in keys]
        if not nodes or {n.tensors[0] for n in nodes} != set(keys):
            raise ValueError("unknown projection")
    sources = {n.inputs[0] for n in nodes}
    plain = net.logits({}, tokens) if reference is None else None
    if verify_logits and reference is None:
        reference = logit_signature(plain, vocab)
    offsets = {n.tensors[0]: mx.zeros((1, len(tokens), n.width)) for n in nodes}

    if objective is None:
        def objective(z):
            return z[target] - z[rival]

    def gap(d):
        observed = {}

        def capture(node, value):
            if node.name in sources:
                observed[node.name] = value[0]

        z = net.logits({}, tokens, capture, _projection_offsets=d)
        return objective(z), z, observed

    (value, logits, observed), derivs = mx.value_and_grad(gap)(offsets)
    mx.eval(observed, derivs, logits, value)
    if verify_logits and logit_signature(logits, vocab) != reference:
        raise ArithmeticError("projection instrumentation changed logits")
    if not np.isclose(
        float(value.item()), float(objective(logits if plain is None else plain).item()), atol=1e-5
    ):
        raise ArithmeticError("projection instrumentation changed contrast")
    return {
        n.tensors[0]: (observed[n.inputs[0]], derivs[n.tensors[0]][0]) for n in nodes
    }


def dot_by_matrix(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("incompatible projection sets")
    with mx.stream(mx.cpu):
        values = []
        for name, (x, y) in left.items():
            u, v = right[name]
            values.append(mx.sum((x @ u.T) * (y @ v.T)))
        out = np.asarray(mx.stack(values)).astype(float)
    if not np.isfinite(out).all():
        raise ArithmeticError("invalid gradient product")
    return out


def gather(parts, masks):
    if not masks or not masks.keys() <= parts.keys():
        raise ValueError("invalid projection mask")
    out = []
    for name, indices in masks.items():
        x, y = parts[name]
        ids = np.asarray(indices)
        if (
            ids.ndim != 1
            or not len(ids)
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= x.shape[1] * y.shape[1]
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("invalid coordinates")
        r, c = np.divmod(ids, x.shape[1])
        out.append(
            mx.sum(
                x[:, mx.array(c.astype("i"))] * y[:, mx.array(r.astype("i"))], axis=0
            )
        )
    result = np.asarray(mx.concatenate(out)).astype(float)
    if not np.isfinite(result).all():
        raise ArithmeticError("invalid sparse gradients")
    return result


def difference(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("incompatible projection sets")
    return {
        k: (mx.concatenate([x, right[k][0]]), mx.concatenate([y, -right[k][1]]))
        for k, (x, y) in left.items()
    }


def cosine(aa, ab, bb):
    if not np.isfinite([aa, ab, bb]).all() or min(aa, bb) <= 0:
        raise ValueError("unmeasurable contrast")
    value = float(ab / np.sqrt(aa * bb))
    if abs(value) > 1.0001:
        raise ArithmeticError("invalid gradient cosine")
    return max(-1.0, min(1.0, value))


def directions(subject, other):
    """Equalize the response on the reference subject after removing one control."""
    a, b = (np.asarray(x, dtype=float) for x in (subject, other))
    if (
        a.ndim != 1
        or a.shape != b.shape
        or not np.isfinite([a, b]).all()
        or min(a @ a, b @ b) <= 0
    ):
        raise ValueError("invalid subject gradients")
    residual = a - b * ((a @ b) / (b @ b))
    if residual @ residual < 1e-10 * (a @ a):
        raise ValueError("no independent subject direction")
    return dict(direct=a / (a @ a), projected=residual / (a @ residual))
