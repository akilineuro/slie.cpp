"""Copy the validated native layout once, without reading or exposing weight values."""

import ctypes as c
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


class _Model(c.Structure):
    _fields_ = (
        [(k, c.c_char_p) for k in ("architecture", "output_tensor")]
        + [(k, c.c_uint64) for k in ("elements", "tensor_bytes", "tensor_count")]
        + [
            (k, c.c_uint32)
            for k in (
                "layers",
                "context",
                "hidden",
                "intermediate",
                "heads",
                "kv_heads",
                "vocab",
                "tied_output",
                "public_prefix_tokens",
                "cpu_q8",
                "cpu_fp32_kv",
            )
        ]
    )


class _Tensor(c.Structure):
    _fields_ = [
        ("name", c.c_char_p),
        ("type", c.c_char_p),
        ("shape", c.POINTER(c.c_uint64)),
        ("rank", c.c_uint64),
        ("offset", c.c_uint64),
        ("bytes", c.c_uint64),
    ]


@dataclass(frozen=True)
class TensorLayout:
    dtype: str
    shape: tuple[int, ...]
    offset: int
    bytes: int


@dataclass(frozen=True)
class ModelLayout:
    architecture: str
    output_tensor: str
    elements: int
    tensor_bytes: int
    layers: int
    context: int
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    vocab: int
    tied_output: bool
    public_prefix_tokens: int
    cpu_q8: bool
    cpu_fp32_kv: bool
    tensors: Mapping[str, TensorLayout]

    def summary(self):
        return {
            "architecture": self.architecture,
            "layers": self.layers,
            "hidden": self.hidden,
            "vocab": self.vocab,
            "tensors": len(self.tensors),
            "output": self.output_tensor,
            "tied": self.tied_output,
            "output_type": self.tensors[self.output_tensor].dtype,
        }

    def computation_graph(self):
        from .graph import from_layout

        return from_layout(self)

    def plan_transfer(self, editable_rows, decisions, minimum):
        """Bound output-only gains on host-approved fixed first-token decisions."""
        from .decision_path import transfer_capacity

        return transfer_capacity(self.computation_graph(), editable_rows, decisions, minimum)

    def validate_protection(self):
        # The current replay solver captures both CPU activation precisions with FP32 KV.
        # A training capture must represent the same execution path as the serving instance.
        if not self.cpu_fp32_kv or self.public_prefix_tokens:
            raise ValueError(
                "protected fitting requires CPU FP32 KV without a public prefix"
            )
        head = self.tensors.get(self.output_tensor)
        if (
            not head
            or head.shape[:2] != (self.hidden, self.vocab)
            or any(d != 1 for d in head.shape[2:])
        ):
            raise ValueError("missing or incompatible output projection")

    def plan_protection(self, repairs, guards):
        self.validate_protection()
        if not repairs or not guards:
            raise ValueError("protected fit needs repairs and guards")
        for r in (*repairs, *guards):
            if len(r.ids) > self.context or any(t >= self.vocab for t in r.ids):
                raise ValueError("task outside loaded model limits")
        targets = {t for r in repairs for t in r.ids[r.first :]}
        if len(targets) > min(self.hidden, self.vocab, 32):
            raise ValueError("repair exceeds protected output rank budget")

        # Shared correct targets need their original activation preserved, not
        # a negative response. Project them out and guard competing decisions.
        if len(targets) == 1 and all(
            len(r.ids) == r.first + 1 for r in (*repairs, *guards)
        ):
            token = next(iter(targets))
            different = sum(r.ids[-1] != token for r in guards)
            if 0 < different < len(guards):
                return token, different
        return None


def read_layout(lib, handle):
    if not hasattr(lib, "slie_get_model_layout") or not hasattr(
        lib, "slie_get_tensor_layout"
    ):
        raise RuntimeError("rebuild slie_engine for model inspection")
    model = lib.slie_get_model_layout
    model.argtypes = [c.c_void_p, c.POINTER(_Model)]
    model.restype = c.c_int
    tensor = lib.slie_get_tensor_layout
    tensor.argtypes = [c.c_void_p, c.c_uint64, c.POINTER(_Tensor)]
    tensor.restype = c.c_int
    m = _Model()
    if not model(handle, c.byref(m)):
        raise RuntimeError("missing model layout")
    table = {}
    for i in range(m.tensor_count):
        t = _Tensor()
        if not tensor(handle, i, c.byref(t)) or not 1 <= t.rank <= 4:
            raise RuntimeError("missing tensor metadata")
        table[t.name.decode()] = TensorLayout(
            t.type.decode(), tuple(t.shape[: t.rank]), t.offset, t.bytes
        )
    if (
        len(table) != m.tensor_count
        or sum(t.bytes for t in table.values()) != m.tensor_bytes
    ):
        raise RuntimeError("incomplete tensor map")
    return ModelLayout(
        m.architecture.decode(),
        m.output_tensor.decode(),
        m.elements,
        m.tensor_bytes,
        m.layers,
        m.context,
        m.hidden,
        m.intermediate,
        m.heads,
        m.kv_heads,
        m.vocab,
        bool(m.tied_output),
        m.public_prefix_tokens,
        bool(m.cpu_q8),
        bool(m.cpu_fp32_kv),
        MappingProxyType(table),
    )
