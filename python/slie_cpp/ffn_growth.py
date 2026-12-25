"""Budget ordinary dense SwiGLU expansion before creating a candidate."""

from dataclasses import dataclass
from math import lcm

# Elements and bytes per GGML block for supported expansion formats.
_BLOCK = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2),
    "Q5_0": (32, 22), "Q4_K": (256, 144), "Q6_K": (256, 210),
}


@dataclass(frozen=True)
class Extension:
    name: str
    axis: int
    added_bytes: int


@dataclass(frozen=True)
class Growth:
    requested: int
    added_width: int
    intermediate: int
    tensor_bytes: int
    extensions: tuple[Extension, ...]


def plan_growth(layout, units, byte_budget):
    """Budget tensor payload only. All layers share the GGUF intermediate width."""
    if type(units) is not int or units < 1 or type(byte_budget) is not int or byte_budget < 0:
        raise ValueError("expected positive units and nonnegative byte budget")
    graph = layout.computation_graph()
    activations = {node.name for node in graph.nodes if node.op == "swiglu"}
    if len(activations) != layout.layers:
        raise ValueError("expected dense SwiGLU")
    multiple = 1
    edits = []
    for node in graph.nodes:
        if node.family != "ffn":
            continue
        name, = node.tensors
        tensor = layout.tensors[name]
        axis = 0 if node.inputs[0] in activations else 1
        if tensor.dtype not in _BLOCK:
            raise ValueError(f"unsupported growth format for {name}")
        block, size = _BLOCK[tensor.dtype]
        width, rows = tensor.shape[:2]
        if width % block or width // block * size * rows != tensor.bytes:
            raise ValueError(f"invalid packed rows for {name}")
        if axis == 0:
            multiple = lcm(multiple, block)
        edits.append((name, axis, tensor.bytes))
    if len(edits) != 3 * layout.layers:
        raise ValueError("incomplete feed-forward bindings")
    extra = (units + multiple - 1) // multiple * multiple
    if layout.intermediate + extra > 0xFFFFFFFF:
        raise ValueError("intermediate width exceeds GGUF uint32")
    extensions = tuple(
        Extension(name, axis, size * extra // layout.intermediate)
        for name, axis, size in edits
    )
    total = sum(item.added_bytes for item in extensions)
    if total > byte_budget:
        raise ValueError(f"growth requires {total} additional tensor bytes")
    return Growth(units, extra, layout.intermediate + extra, total, extensions)


def export_empty(merger, model, parent_sha256, destination, layout, units, byte_budget):
    """Create a new, offline GGUF only after the native layout agrees on payload."""
    import subprocess

    plan = plan_growth(layout, units, byte_budget)
    result = subprocess.run(
        [merger, "--grow-ffn", model, destination, parent_sha256,
         str(plan.added_width), str(plan.tensor_bytes)],
        check=True, capture_output=True, text=True,
    )
    return plan, result.stdout.strip()
