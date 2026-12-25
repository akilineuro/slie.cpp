"""Read-only local error decomposition on the debugger's validated dense graph."""
import math

import mlx.core as mx
import numpy as np

from .derivative_check import objective
from .internal_debug import log_odds


def reference_logits(net, weights, tokens):
    """CPU double precision execution with explicit RMS, rotary and GQA equations."""
    width = net.width
    length = len(tokens)
    if (not 0 < length <= min(net.context, 512) or width % 2 or
            any(type(t) is not int or not 0 <= t < net.w["token_embd.weight"].shape[0]
                for t in tokens)):
        raise ValueError("invalid reference input")

    def heads(x):
        return x.reshape(length, -1, width).transpose(1, 0, 2)

    def execute(node, *inputs):
        if node.op == "embedding":
            return net.w[node.tensors[0]][mx.array(tokens)].astype(mx.float64)
        w = [weights.get(k, net.w[k]).astype(mx.float64) for k in node.tensors]
        x = inputs[0]
        if node.op == "rms":
            return x * mx.rsqrt(mx.mean(x*x, axis=-1, keepdims=True) + net.eps) * w[0]
        if node.op in ("linear", "last_linear"):
            z = (x[-1] if node.op == "last_linear" else x) @ w[0].T
            return z + w[1] if len(w) > 1 else z
        if node.op in ("rope", "rope_interleaved"):
            h = heads(x)
            if node.op == "rope":
                a,b = mx.split(h, 2, axis=-1)
                return mx.concatenate([a*c - b*s, a*s + b*c], axis=-1)
            a,b = h[..., ::2], h[..., 1::2]
            return mx.stack([a*c - b*s, a*s + b*c],axis=-1).reshape(h.shape)
        if node.op == "causal_attention":
            k,v = inputs[1],heads(inputs[2])
            n = x.shape[0] // k.shape[0]
            q = x.reshape(k.shape[0], n, length, width)
            logits = (q @ k[:,None].transpose(0,1,3,2)) / math.sqrt(width)
            attn = mx.softmax(mx.where(causal, logits, -mx.inf), axis=-1)
            out = attn @ v[:,None]
            return out.reshape(x.shape).transpose(1,0,2).reshape(length,node.width)
        if node.op == "add":
            return x + inputs[1]
        if node.op == "swiglu":
            return x * mx.sigmoid(x) * inputs[1]
        raise ValueError("unknown reference operation")

    with mx.stream(mx.cpu):
        theta = np.outer(np.arange(length), net.base ** (-np.arange(width//2)/(width//2)))
        c = mx.array(np.cos(theta), dtype=mx.float64)
        s = mx.array(np.sin(theta), dtype=mx.float64)
        positions = mx.arange(length)
        causal = positions[:,None] >= positions[None,:]
        result = net.graph.evaluate(execute)
        if result.dtype != mx.float64:
            raise ArithmeticError("invalid reference precision")
        return result


def decompose(requested, stored, gradient, reference_gradient, reference_change,
              logits_change, observed):
    """Signed terms telescope from the requested first-order forecast to measurement."""
    vectors = [np.asarray(x, dtype=float) for x in
               (requested, stored, gradient, reference_gradient)]
    if (not vectors[0].size or vectors[0].ndim != 1
            or any(x.shape != vectors[0].shape or not np.isfinite(x).all() for x in vectors)
            or not all(math.isfinite(x) for x in (reference_change, logits_change, observed))):
        raise ValueError("invalid correction measurements")
    request, actual, g, exact = vectors
    forecast, rounded, slope = float(g @ request), float(g @ actual), float(exact @ actual)
    terms = dict(weight_addition=rounded-forecast, gradient=slope-rounded,
                 curvature=reference_change-slope, forward=logits_change-reference_change,
                 reduction=observed-logits_change)
    if not all(map(math.isfinite,terms.values())) or not math.isclose(
            math.fsum([forecast,*terms.values()]),observed,rel_tol=1e-12,abs_tol=1e-12):
        raise ArithmeticError("invalid precision decomposition")
    return dict(forecast=forecast, observed=observed, terms=terms,
                lost_coordinates=int(np.count_nonzero((request != 0) & (actual == 0))),
                requested_coordinates=int(np.count_nonzero(request)))


def materialize(space, delta):
    """Mirror the fitter's indexed FP32 addition and read back the selected entries."""
    delta = np.asarray(delta, dtype=np.float32)
    if delta.shape != (space.size,) or not np.isfinite(delta).all():
        raise ValueError("invalid proposal")
    off, weights, values = 0, {}, []
    for k,ix in space.indices.items():
        w = space.weights[k]
        d = mx.array(delta[off:off+ix.size])
        z = w.flatten().at[ix].add(d)
        weights[k] = z.reshape(w.shape)
        values.append(z[ix])
        off += ix.size
    mx.eval(weights,values)
    return weights, np.concatenate([np.asarray(x).astype(float) for x in values])


def measure(space, tokens, target, center, direction, scales, device):
    """Hold one target fixed across probes. No fitting, cache mutation or export."""
    net = space.net
    if (net.analysis and device != mx.cpu) or not 0 <= target < net.w["token_embd.weight"].shape[0]:
        raise ValueError("invalid device or target")
    center = np.asarray(center,dtype=float)
    direction = np.asarray(direction,dtype=float)
    if (center.shape != (space.size,) or direction.shape != center.shape or not scales
            or not np.isfinite(direction).all() or not all(math.isfinite(v) and v for v in scales)):
        raise ValueError("invalid direction or scales")

    def gradient(fn, weights):
        def loss(w):
            z = fn(net,w,tokens)
            return log_odds(z,target),z
        (value,z),grad = mx.value_and_grad(loss)(weights)
        vector = mx.concatenate([grad[k].flatten()[ix] for k,ix in space.indices.items()])
        mx.eval(value,z,vector)
        return float(value.item()), objective(z,target,None), np.asarray(vector).astype(float)

    with mx.stream(device):
        base, old = materialize(space,center)
        value, precise, g = gradient(type(net).logits,base)
    with mx.stream(mx.cpu):
        w64 = {k:w.astype(mx.float64) for k,w in base.items()}
        _,ref,g64 = gradient(reference_logits,w64)
    rows = []
    for scale in scales:
        delta = (center + direction*scale).astype(np.float32)
        with mx.stream(device):
            changed, new = materialize(space,delta)
            z = net.logits(changed,tokens)
            measured = float(log_odds(z,target).item()) - value
            logits_change = objective(z,target,None) - precise
        with mx.stream(mx.cpu):
            ref_change = objective(reference_logits(net,changed,tokens),target,None) - ref
        result = decompose(delta.astype(float)-center, new-old, g, g64,
                           ref_change, logits_change, measured)
        rows.append(dict(scale=scale, **result))
    return dict(device=str(device), base=value, reference=ref, probes=rows)
