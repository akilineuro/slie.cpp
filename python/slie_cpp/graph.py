"""Immutable, backend-independent inference dependencies from a validated tensor layout."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Operation:
    name: str
    op: str
    inputs: tuple[str, ...]
    tensors: tuple[str, ...]
    width: int
    family: str = ""


@dataclass(frozen=True)
class Graph:
    architecture: str
    nodes: tuple[Operation, ...]

    def __post_init__(self):
        seen = set()
        for node in self.nodes:
            if node.name in seen or node.width <= 0 or not seen.issuperset(node.inputs):
                raise ValueError(f"invalid operation or dependencies: {node.name}")
            seen.add(node.name)
        if not seen:
            raise ValueError("empty graph")

    @property
    def candidates(self):
        return {n.tensors[0]: n.family for n in self.nodes if n.family}

    def evaluate(self, execute, observe=None):
        values = {}
        remaining = {}
        for node in self.nodes:
            for name in node.inputs:
                remaining[name] = remaining.get(name, 0) + 1
        for node in self.nodes:
            value = execute(node, *(values[name] for name in node.inputs))
            if observe is not None:
                observe(node, value)
            values[node.name] = value
            for name in node.inputs:
                remaining[name] -= 1
                if remaining[name] == 0:
                    del values[name]
        return values[self.nodes[-1].name]


def qwen2_graph(shapes, depth, hidden, intermediate, heads, kv_heads, vocab):
    return dense_graph(
        "qwen2", shapes, depth, hidden, intermediate, heads, kv_heads, vocab
    )


def dense_graph(
    architecture, shapes, depth, hidden, intermediate, heads, kv_heads, vocab
):
    """Bind validated dense layouts in GGML order. Preserve rotary pairing explicitly."""
    if architecture not in ("qwen2", "llama", "gemma3"):
        raise ValueError("no graph adapter for " + architecture)
    biased = architecture == "qwen2"
    gemma = architecture == "gemma3"
    rotary = "rope_interleaved" if architecture == "llama" else "rope"
    width = hidden // max(1, heads)
    if gemma:
        shape = shapes.get("blk.0.attn_q_norm.weight")
        if not shape or shape[0] <= 0:
            raise ValueError("missing head normalization")
        width = shape[0]
    if (
        min(depth, hidden, intermediate, heads, kv_heads, vocab) < 1
        or (not gemma and hidden % heads)
        or heads % kv_heads
        or width % 2
    ):
        raise ValueError("invalid dense dimensions")
    kv = width * kv_heads
    query = width * heads
    nodes = []
    used = set()

    def bind(name, *dims):
        actual = tuple(shapes.get(name, ()))
        if actual[: len(dims)] != dims or any(x != 1 for x in actual[len(dims) :]):
            raise ValueError(f"incompatible or missing tensor: {name}")
        used.add(name)
        return name

    def add(name, op, inputs, width, *weights, family=""):
        nodes.append(Operation(name, op, inputs, weights, width, family))
        return name

    embedding = bind("token_embd.weight", hidden, vocab)
    x = add(
        "embedding", "scaled_embedding" if gemma else "embedding", (), hidden, embedding
    )
    for i in range(depth):
        prefix = f"blk.{i}."

        def linear(part, source, n, m, family, bias=False, prefix=prefix):
            name = prefix + part
            weights = [bind(name + ".weight", n, m)]
            if bias:
                weights.append(bind(name + ".bias", m))
            return add(name, "linear", (source,), m, *weights, family=family)

        u = add(
            prefix + "attn_norm",
            "rms",
            (x,),
            hidden,
            bind(prefix + "attn_norm.weight", hidden),
        )
        q, k, v = [
            linear("attn_" + key, u, hidden, size, "attn", biased)
            for key, size in zip("qkv", (query, kv, kv), strict=True)
        ]
        if gemma:
            q = add(
                prefix + "q_norm",
                "head_rms",
                (q,),
                query,
                bind(prefix + "attn_q_norm.weight", width),
            )
            k = add(
                prefix + "k_norm",
                "head_rms",
                (k,),
                kv,
                bind(prefix + "attn_k_norm.weight", width),
            )
        q = add(prefix + "q_rot", rotary, (q,), query)
        k = add(prefix + "k_rot", rotary, (k,), kv)
        y = add(
            prefix + "attention",
            "hybrid_attention" if gemma else "causal_attention",
            (q, k, v),
            query,
        )
        y = linear("attn_output", y, query, hidden, "attn")
        if gemma:
            y = add(
                prefix + "post_attention",
                "rms",
                (y,),
                hidden,
                bind(prefix + "post_attention_norm.weight", hidden),
            )
        x = add(prefix + "residual", "add", (x, y), hidden)
        u = add(
            prefix + "ffn_norm",
            "rms",
            (x,),
            hidden,
            bind(prefix + "ffn_norm.weight", hidden),
        )
        up = linear("ffn_up", u, hidden, intermediate, "ffn")
        gate = linear("ffn_gate", u, hidden, intermediate, "ffn")
        z = add(
            prefix + "activation",
            "geglu" if gemma else "swiglu",
            (gate, up),
            intermediate,
        )
        z = linear("ffn_down", z, intermediate, hidden, "ffn")
        if gemma:
            z = add(
                prefix + "post_ffw",
                "rms",
                (z,),
                hidden,
                bind(prefix + "post_ffw_norm.weight", hidden),
            )
        x = add(prefix + "block", "add", (x, z), hidden)
    x = add("output_norm", "rms", (x,), hidden, bind("output_norm.weight", hidden))
    output = (
        bind("output.weight", hidden, vocab) if "output.weight" in shapes else embedding
    )
    bias = [bind("output.bias", vocab)] if biased and "output.bias" in shapes else []
    add("logits", "last_linear", (x,), vocab, output, *bias)
    if set(shapes) != used:
        raise ValueError("unbound tensor in graph")
    return Graph(architecture, tuple(nodes))


def from_layout(layout):
    return dense_graph(
        layout.architecture,
        {k: v.shape for k, v in layout.tensors.items()},
        layout.layers,
        layout.hidden,
        layout.intermediate,
        layout.heads,
        layout.kv_heads,
        layout.vocab,
    )
