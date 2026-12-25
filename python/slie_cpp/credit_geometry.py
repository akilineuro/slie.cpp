"""Read-only first-order signals for frozen FFN expansion planning."""
import numpy as np


def down_signals(net, parts, spans, units):
    """Compute gradients on the potential down columns at paired-input initialization.

    A new FFN slot copies both parent inputs and has zero output weight.
    Its local down derivative is the parent's activation times the adjoint.
    """
    if type(units) is not int or units < 1 or set(spans) != {"operand", "instruction"}:
        raise ValueError("invalid credit plan")
    activations = {op.name for op in net.graph.nodes if op.op == "swiglu"}
    names = [op.tensors[0] for op in net.graph.nodes
             if op.family == "ffn" and op.inputs[0] in activations]
    if not names or len(names) != len(activations):
        raise ValueError("missing FFN down projections")
    ranges = {name: slice(*span) for name, span in spans.items()}
    ranges["full"] = slice(None)
    outputs = {k: [] for k in ranges}
    for name in names:
        x, dy = (np.asarray(a) for a in parts[name])
        if (x.ndim != 2 or dy.ndim != 2 or x.shape[0] != dy.shape[0]
                or units > x.shape[1]):
            raise ValueError("invalid FFN factors")
        selected = np.arange(units)*x.shape[1]//units
        seed = x[:, selected].astype("f8")
        adjoint = dy.astype("f8")
        for key, region in ranges.items():
            outputs[key].append((seed[region].T @ adjoint[region]).ravel())
    result = {k: np.concatenate(v) for k,v in outputs.items()}
    result["joint"] = result["instruction"] + result["operand"]
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ArithmeticError("nonfinite position signal")
    return result


def held_out_response(credit, full, signs):
    """Score each block against a direction from all other balanced blocks.

    Each four-row block is ordered by instruction then input. Labels select
    the direction of improvement of the same two-logit contrast in every row.
    """
    g, h, y = [np.asarray(v, dtype="f8") for v in (credit, full, signs)]
    if (g.ndim != 2 or g.shape != h.shape or len(g) < 8 or len(g) % 4
            or y.shape != (len(g),) or not np.isin(y, [-1, 1]).all()
            or not np.isfinite(g).all() or not np.isfinite(h).all()):
        raise ValueError("invalid contrast panel")
    labels = y.reshape(-1,2,2)
    if labels.sum(1).any() or labels.sum(2).any():
        raise ValueError("unbalanced instruction or operand")
    def unit(rows):
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ArithmeticError("unmeasurable gradient")
        return rows / norms

    credited, physical = unit(g), unit(h)
    blocks = (credited * y[:,None]).reshape(len(g)//4,4,-1).mean(1)
    # Exclude held-out rows before reduction so they cannot influence rounding.
    directions = unit(np.stack([np.delete(blocks, i, axis=0).mean(0) for i in range(len(blocks))]))
    def scores(rows):
        return np.einsum("ijd,id->ij", rows.reshape(len(blocks),4,-1), directions) * y.reshape(-1,4)
    return scores(credited), scores(physical)
