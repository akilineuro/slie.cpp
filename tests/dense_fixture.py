"""Small deterministic GGUF for testing dense grouped-query decoders."""

from math import prod
from random import Random
from struct import pack

from gguf_fixture import string


def fixture(
    *,
    tied=False,
    extra=None,
    metadata=None,
    drop=None,
    perturb=None,
    width=32,
    omit_kv=False,
    encode=None,
):
    rng = Random(3102)
    vocab = ["<unk>", "<s>", "</s>"] + [f"word{i}" for i in range(29)]
    fields = {
        "general.architecture": pack("<I", 8) + string("llama"),
        "tokenizer.ggml.model": pack("<I", 8) + string("llama"),
        "tokenizer.ggml.tokens": pack("<IIQ", 9, 8, len(vocab))
        + b"".join(map(string, vocab)),
        "tokenizer.ggml.scores": pack("<IIQ", 9, 6, len(vocab)) + bytes(4 * len(vocab)),
        "tokenizer.ggml.token_type": pack("<IIQ", 9, 5, len(vocab))
        + pack("<32i", 2, 3, 3, *[1] * 29),
        "llama.attention.layer_norm_rms_epsilon": pack("<If", 6, 1e-5),
        "llama.rope.freq_base": pack("<If", 6, 8192.0),
    }
    for key, value in {
        "block_count": 2,
        "context_length": 512,
        "embedding_length": width,
        "feed_forward_length": 2 * width,
        "attention.head_count": width // 8,
        "attention.head_count_kv": width // 16,
        "rope.dimension_count": 8,
    }.items():
        fields["llama." + key] = pack("<II", 4, value)
    if omit_kv:
        del fields["llama.attention.head_count_kv"]
    fields.update(metadata or {})
    shapes = {"token_embd.weight": (width, 32), "output_norm.weight": (width,)}
    if not tied:
        shapes["output.weight"] = (width, 32)
    for i in range(2):
        for name, dims in {
            "attn_norm": (width,),
            "attn_q": (width, width),
            "attn_k": (width, width // 2),
            "attn_v": (width, width // 2),
            "attn_output": (width, width),
            "ffn_norm": (width,),
            "ffn_gate": (width, 2 * width),
            "ffn_up": (width, 2 * width),
            "ffn_down": (2 * width, width),
        }.items():
            shapes[f"blk.{i}.{name}.weight"] = dims
    if drop:
        del shapes[drop]
    shapes.update(extra or {})
    header = pack("<4sIQQ", b"GGUF", 3, len(shapes), len(fields))
    header += b"".join(string(key) + value for key, value in fields.items())
    data = bytearray()
    for name, dims in shapes.items():
        data.extend(bytes(-len(data) % 32))
        if encode is not None:
            kind, raw = encode(name, dims)
        else:
            kind = 0
        header += (
            string(name)
            + pack("<I", len(dims))
            + pack("<" + "Q" * len(dims), *dims)
            + pack("<IQ", kind, len(data))
        )
        if encode is not None:
            data.extend(raw)
            continue
        for index in range(prod(dims)):
            value = rng.uniform(-0.2, 0.2) + (1 if "norm" in name else 0)
            if perturb and (name, index) == perturb[:2]:
                value += perturb[2]
            data.extend(pack("<f", value))
    return header + bytes(-len(header) % 32) + data
