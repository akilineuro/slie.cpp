from math import prod
from struct import pack


def string(text):
    raw = text.encode()
    return pack("<Q", len(raw)) + raw


def fixture(*, tied=False, drop=None, rename=None, reshape=None, overrides=None):
    fields = {
        "general.architecture": pack("<I", 8) + string("qwen2"),
        "tokenizer.ggml.tokens": pack("<IIQ", 9, 8, 3) + b"".join(map(string, "abc")),
        "qwen2.attention.layer_norm_rms_epsilon": pack("<If", 6, 1e-6),
    }
    for key, val in {"block_count": 1, "context_length": 8, "embedding_length": 4,
                     "feed_forward_length": 6, "attention.head_count": 2,
                     "attention.head_count_kv": 1}.items():
        fields["qwen2." + key] = pack("<II", 4, val)
    fields.update(overrides or {})
    shapes = {
        "token_embd.weight": (4, 3), "output_norm.weight": (4,),
        "blk.0.attn_norm.weight": (4,), "blk.0.ffn_norm.weight": (4,),
        "blk.0.attn_q.weight": (4, 4), "blk.0.attn_q.bias": (4,),
        "blk.0.attn_k.weight": (4, 2), "blk.0.attn_k.bias": (2,),
        "blk.0.attn_v.weight": (4, 2), "blk.0.attn_v.bias": (2,),
        "blk.0.attn_output.weight": (4, 4), "blk.0.ffn_down.weight": (6, 4),
        "blk.0.ffn_gate.weight": (4, 6), "blk.0.ffn_up.weight": (4, 6),
    }
    if not tied:
        shapes["output.weight"] = (4, 3)
    if drop:
        del shapes[drop]
    if rename:
        shapes[rename] = (4,)
    shapes.update(reshape or {})
    header = pack("<4sIQQ", b"GGUF", 3, len(shapes), len(fields))
    header += b"".join(string(k) + v for k, v in fields.items())
    data = bytearray()
    for name, dims in shapes.items():
        data.extend(bytes(-len(data) % 32))
        header += string(name) + pack("<I", len(dims)) + pack("<" + "Q"*len(dims), *dims)
        header += pack("<IQ", 0, len(data))
        for i in range(prod(dims)):
            data.extend(pack("<f", i if name == "token_embd.weight" else -1))
    return header + bytes(-len(header) % 32) + data
