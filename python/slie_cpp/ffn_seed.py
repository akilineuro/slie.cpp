"""Offline MLX initialization for inactive slots in a widened dense FFN."""

import mlx.core as mx


def initialize(net, plan, *, seed_inputs):
    """Return trainable slices and a function assembling full frozen-base matrices.

    Copy paired, evenly spaced parent gate and up rows. Down columns remain
    exactly zero, so the first gradient can enter through the down projection.
    """
    if net.analysis or net.graph.architecture != "qwen2":
        raise ValueError("expected an editable Qwen2 decoder")
    count = plan.requested
    start = plan.intermediate - plan.added_width
    if not 0 < count <= min(plan.added_width, start):
        raise ValueError("invalid active width for parent")
    edits = {e.name: e for e in plan.extensions}
    if set(edits) != {k for k, family in net.families.items() if family == "ffn"}:
        raise ValueError("inconsistent growth graph")
    params = {}
    checks = []
    for name, edit in edits.items():
        w = net.w[name]
        # Native GGML dimensions are reversed in the decoder.
        rows = w if edit.axis == 1 else w.T
        if rows.shape[0] != plan.intermediate:
            raise ValueError("wrong expanded width")
        checks.append(mx.all(rows[start:] == 0))
        if seed_inputs and edit.axis == 1:
            indices = mx.array([i * start // count for i in range(count)])
            params[name] = rows[indices]
        else:
            params[name] = mx.zeros_like(rows[start:start+count])
    if not mx.all(mx.stack(checks)).item():
        raise ValueError("refusing to overwrite occupied expansion")

    def assemble(values):
        if set(values) != set(params):
            raise ValueError("missing or extra expansion slices")
        result = {}
        for name, edit in edits.items():
            w = net.w[name]
            rows = w if edit.axis == 1 else w.T
            patch = values[name]
            if patch.shape != (count, rows.shape[1]) or patch.dtype != w.dtype:
                raise ValueError("invalid expansion slice")
            # Preserve the decoded row-major storage. A transposed result can
            # switch MLX matmul kernels even when the coefficients are equal.
            if edit.axis == 1:
                result[name] = mx.concatenate([w[:start], patch, w[start+count:]], axis=0)
            else:
                result[name] = mx.concatenate(
                    [w[:, :start], patch.T, w[:, start+count:]], axis=1
                )
        return result

    return params, assemble
