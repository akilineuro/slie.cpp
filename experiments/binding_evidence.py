"""Read-only two-label sensitivity on the selected matrices of an offline trial."""
import numpy as np


def energy(parts, selected):
    """Fraction of each squared derivative norm captured by a coordinate mask."""
    result = {}
    for name, values in parts.items():
        flat = np.asarray(values, dtype=np.float64).reshape(-1)
        if not flat.size or not np.isfinite(flat).all():
            raise ValueError("invalid derivative")
        ix = np.asarray(selected)
        if (ix.dtype.kind not in "iu" or ix.ndim != 1 or not ix.size
                or len(np.unique(ix)) != ix.size or ix.min() < 0 or ix.max() >= flat.size):
            raise ValueError("invalid mask")
        total = float(np.sum(flat**2))
        kept = float(np.sum(flat[ix]**2))
        if not np.isfinite(total):
            raise ValueError("invalid derivative energy")
        result[name] = dict(total=total, kept=kept, fraction=kept/total if total else None)
    return result


def binding(net, origin, mask, rows):
    import mlx.core as mx

    first, second = [r for r in rows if r["repair"]]
    a, b = first["target"], second["target"]
    if a == b or first["x"] == second["x"]:
        raise ValueError("need different prompts and labels")
    gradients = []
    for row in (first, second):
        def contrast(weights, row=row):
            logits = net.logits(weights, row["x"])
            return logits[a] - logits[b]
        g = mx.grad(contrast)(origin)
        mx.eval(g)
        gradients.append(g)
    result = {}
    for key, ids in mask.items():
        u, v = (np.asarray(g[key],dtype=float) for g in gradients)
        # The difference cancels any prompt-independent offset to a or b.
        contrast, preference = (u-v)/2, (u+v)/2
        result[key] = energy({"binding":contrast, "label_preference":preference}, ids)
        result[key]["independent"] = independent_energy(contrast, preference, ids)
    return result


def independent_energy(binding, preference, ids):
    """Squared task derivative available at unit edit norm and zero label shift."""
    def residual(x, y):
        denom = float(np.sum(y*y))
        if denom:
            x = x - y * (np.sum(x*y) / denom)
        return float(np.sum(x*x))

    x, y = (np.asarray(v,dtype=float).reshape(-1) for v in (binding,preference))
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("incompatible contrast directions")
    total = residual(x,y)
    kept = residual(x[ids],y[ids])
    if not np.isfinite(total+kept):
        raise ValueError("invalid projected energy")
    return dict(total=total, kept=kept, fraction=kept/total if total else None)
