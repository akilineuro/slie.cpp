"""Offline recurrent residual for one frozen dense graph. No global request state."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Site:
    source: str
    projection: str
    hidden: int
    width: int

    @property
    def parameter_bytes(self):
        return 4 * (4 * self.hidden + 1) * self.width

    @property
    def state_bytes(self):
        return 4 * self.width


def plan(graph, width, budget):
    """Use the central SwiGLU block with later attention available. No label search."""
    if type(width) is not int or width < 1 or type(budget) is not int or budget < 0:
        raise ValueError("invalid branch size or budget")
    by_name = {n.name: n for n in graph.nodes}
    sites = []
    for node in graph.nodes:
        if node.family != "ffn" or node.op != "linear":
            continue
        activation = by_name[node.inputs[0]]
        if activation.op != "swiglu":
            continue
        gate, up = (by_name[k] for k in activation.inputs)
        source = by_name[gate.inputs[0]]
        if (
            gate.inputs != up.inputs
            or source.op != "rms"
            or source.width != node.width
            or len(node.tensors) != 1
        ):
            raise ValueError("incompatible feed-forward site")
        sites.append(Site(source.name, node.tensors[0], node.width, width))
    if len(sites) < 2:
        raise ValueError("requires multiple dense blocks")
    site = sites[(len(sites) - 1) // 2]
    if site.parameter_bytes > budget:
        raise ValueError(f"requires {site.parameter_bytes} parameter bytes")
    return site


def initialize(site, seed):
    import mlx.core as mx

    shape = (site.width, site.hidden)
    keys = mx.random.split(mx.random.key(seed), 3)
    params = {
        name: mx.random.normal(shape, key=keys[i]) * site.hidden**-0.5
        for i, name in enumerate(("write", "forget", "read"))
    }
    params["bias"] = mx.linspace(0, 4, site.width) if site.width > 1 else mx.zeros((1,))
    params["output"] = mx.zeros((site.hidden, site.width))
    return params


def scan(site, params, inputs, state=None, *, reset_each=False):
    """One independent sequence. Caller owns the returned state and any prefix fork."""
    import mlx.core as mx

    shapes = {k: (site.width, site.hidden) for k in ("write", "forget", "read")}
    shapes.update(bias=(site.width,), output=(site.hidden, site.width))
    if set(shapes) != set(params) or any(
        params[k].shape != s or params[k].dtype != mx.float32 for k, s in shapes.items()
    ):
        raise ValueError("invalid branch parameters")
    if (
        inputs.ndim != 2
        or not inputs.shape[0]
        or inputs.shape[1] != site.hidden
        or inputs.dtype != mx.float32
    ):
        raise ValueError("expected one nonempty FP32 sequence")
    if type(reset_each) is not bool or (reset_each and state is not None):
        raise ValueError("reset control cannot resume prefix state")
    if state is None:
        state = mx.zeros((site.width,))
    if state.shape != (site.width,) or state.dtype != mx.float32:
        raise ValueError("invalid state")
    outputs = []
    for i in range(inputs.shape[0]):
        x = inputs[i]
        keep = mx.sigmoid(params["forget"] @ x + params["bias"])
        proposed = mx.tanh(params["write"] @ x)
        state = keep * (0 if reset_each else state) + (1 - keep) * proposed
        outputs.append(params["output"] @ (mx.sigmoid(params["read"] @ x) * state))
    return mx.stack(outputs), state
