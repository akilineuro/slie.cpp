"""One bounded, offline FP32 projection step on approved token decisions."""

import math
import subprocess
from pathlib import Path

from .evaluation.engine import sha


def validate(rows, vocab, context):
    if not 1 <= len(rows) <= 32:
        raise ValueError("expected 1..32 training decisions")
    seen = set()
    cost = 0
    for prefix, target in rows:
        if not 0 < len(prefix) <= min(context, 512) or any(
            type(t) is not int or not 0 <= t < vocab for t in (*prefix, target)
        ):
            raise ValueError("invalid training decision")
        if tuple(prefix) in seen:
            raise ValueError("repeated training prefix")
        seen.add(tuple(prefix))
        cost += len(prefix)
    if cost > 2048:
        raise ValueError("training token budget exceeded")


def sparse_step(weights, gradients, budget, radius):
    """Steepest descent in an L2 ball with a global coordinate budget."""
    import numpy as np

    if type(budget) is not int or not 1 <= budget <= 1 << 20:
        raise ValueError("invalid coordinate budget")
    if (
        type(radius) not in (int, float)
        or not math.isfinite(radius)
        or not 0 < radius <= 1
    ):
        raise ValueError("invalid step radius")
    if not weights or gradients.keys() != weights.keys():
        raise ValueError("unbound projection")
    best = []
    for name in sorted(weights):
        g = np.asarray(gradients[name])
        w = np.asarray(weights[name])
        if g.ndim != 2 or g.shape != w.shape or not np.isfinite(g).all():
            raise ValueError("invalid projection gradient")
        scores = np.abs(g.ravel())
        count = min(budget, scores.size)
        if not count:
            raise ValueError("empty projection")
        threshold = np.partition(scores, scores.size - count)[scores.size - count]
        large = np.flatnonzero(scores > threshold)
        tied = np.flatnonzero(scores == threshold)[: count - len(large)]
        best.extend(
            (-float(scores[i]), name, int(i))
            for i in np.concatenate((large, tied))
            if scores[i]
        )
        best = sorted(best)[:budget]
    norm = math.sqrt(math.fsum(x * x for x, _, _ in best))
    if not norm or not math.isfinite(norm):
        raise ValueError("no descent direction")
    result = []
    for _, name, i in best:
        g = float(np.asarray(gradients[name]).flat[i])
        v = np.float32(np.asarray(weights[name]).flat[i])
        delta = np.float32(-radius * g / norm)
        if not np.isfinite(v + delta):
            raise ValueError("nonfinite update")
        if v + delta != v:
            result.append((name, i, float(delta)))
    if not result:
        raise ValueError("no representable update")
    return result


def fit(model, parent, build, folder, rows, *, budget, radius):
    """Export a separate candidate. No serving, registration or promotion."""
    import mlx.core as mx
    import numpy as np

    from .internal_debug import load_decoder

    model, build, folder = map(Path, (model, build, folder))
    if sha(model) != parent:
        raise ValueError("unapproved parent")
    layout = subprocess.check_output(
        [build / "slie", "inspect", model, "--tensors"], text=True
    )
    types = [line.split()[1] for line in layout.splitlines()[1:]]
    if not types or set(types) != {"F32"}:
        raise ValueError("offline training requires FP32 storage")
    folder.mkdir(exist_ok=False)
    net, _ = load_decoder(model, folder, build, analysis=True)
    validate(rows, net.w["token_embd.weight"].shape[0], net.context)

    def objective(w):
        losses = []
        for tokens, target in rows:
            z = net.logits(w, tokens)
            losses.append(mx.logsumexp(z) - z[target])
        return mx.mean(mx.stack(losses))

    with mx.stream(mx.cpu):
        loss, grads = mx.value_and_grad(objective)(net.candidates)
        mx.eval(loss, grads)
        weights = {k: np.asarray(net.w[k]) for k in net.graph.candidates}
        gradients = {k: np.asarray(g) for k, g in grads.items()}
        edits = sparse_step(weights, gradients, budget, radius)
    if not math.isfinite(loss.item()):
        raise ValueError("invalid loss")
    plan = folder / "plan.txt"
    with plan.open("x") as f:
        print("SLIE_F32_V1", parent, len(edits), file=f)
        for name, index, delta in edits:
            print(name, index, format(delta, ".9g"), file=f)
    out = folder / "candidate.gguf"
    digest = subprocess.check_output(
        [build / "slie-attention-weights", model, plan, out, "--offline-f32"], text=True
    ).strip()
    if digest != sha(out) or digest == parent or sha(model) != parent:
        raise ValueError("checkpoint identity changed")
    return {
        "parent": parent,
        "candidate": digest,
        "architecture": net.graph.architecture,
        "loss": loss.item(),
        "coordinates": len(edits),
        "available": len(weights),
        "projections": len({name for name, _, _ in edits}),
        "predicted_delta": math.fsum(
            float(gradients[k].flat[i]) * v for k, i, v in edits
        ),
        "plan": sha(plan),
    }
