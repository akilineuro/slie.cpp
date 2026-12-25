"""Pack only additional SwiGLU slots. Native export audits every decoded slice."""

import hashlib
import struct
import subprocess
import tempfile

import numpy as np

from .ffn_growth import _BLOCK, plan_growth


def _bytes(values):
    return np.ascontiguousarray(values).view("u1").reshape(len(values), -1)


def _quantize(x, scale, limit):
    q = np.divide(x, scale, out=np.zeros_like(x), where=scale != 0)
    q = np.clip(np.rint(q), -limit-1, limit)
    return (q + limit + 1).astype("u1"), q * scale


def _pack(x, dtype):
    if dtype == "F32":
        return x.tobytes(), x
    if dtype == "F16":
        half = x.astype("<f2")
        return half.tobytes(), half.astype("<f4")
    if dtype == "BF16":
        bits = x.view("<u4")
        upper = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")
        return upper.tobytes(), (upper.astype("<u4") << 16).view("<f4")
    if dtype == "Q5_0":
        blocks = x.reshape(-1, 32)
        d = (np.max(np.abs(blocks), axis=1, keepdims=True) / 15).astype("<f2")
        u, restored = _quantize(blocks, d.astype("<f4"), 15)
        high = np.packbits(u >> 4, axis=1, bitorder="little")
        low = (u[:, :16] & 15) | (u[:, 16:] << 4)
        raw = np.concatenate((_bytes(d), high, low), axis=1)
        return raw.tobytes(), restored.reshape(x.shape)

    # Use local group scales and a shared FP16 multiplier per 256-value tile.
    # Matching scale/minimum codes in Q4_K make zero exactly representable.
    q4 = dtype == "Q4_K"
    group, limit, cap = (32, 7, 63) if q4 else (16, 31, 127)
    blocks = x.reshape(-1, 256 // group, group)
    maxima = np.max(np.abs(blocks), axis=2) / limit
    d = (maxima.max(axis=1, keepdims=True) / cap).astype("<f2")
    d[(d == 0) & (maxima.max(axis=1, keepdims=True) > 0)] = 2**-24
    factor = d.astype("<f4")
    relative = np.divide(maxima, factor, out=np.zeros_like(maxima), where=factor != 0)
    codes = np.where(maxima == 0, 0, np.clip(np.rint(relative), 1, cap)).astype("u1")
    u, restored = _quantize(blocks, (factor * codes)[:, :, None], limit)
    if q4:
        first, last = codes[:, :4], codes[:, 4:]
        combined = first | ((last >> 4) << 6)
        low = (last & 15) * 17
        lanes = u.reshape(-1, 4, 2, 32)
        packed = (lanes[:, :, 0] | (lanes[:, :, 1] << 4)).reshape(len(d), -1)
        raw = np.concatenate((_bytes(d), _bytes(d*8), combined, combined, low, packed), axis=1)
    else:
        lanes = u.reshape(-1, 2, 4, 32)
        low = (lanes[:, :, :2] & 15) | (lanes[:, :, 2:] << 4)
        high = np.bitwise_or.reduce(
            (lanes >> 4) << np.array([0, 2, 4, 6], dtype="u1")[None, None, :, None], axis=2
        )
        raw = np.concatenate((_bytes(low), _bytes(high), codes, _bytes(d)), axis=1)
    return raw.tobytes(), restored.reshape(x.shape)


def pack(rows, dtype):
    x = np.ascontiguousarray(rows, dtype="<f4")
    if dtype not in _BLOCK or x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected a finite supported matrix")
    block, size = _BLOCK[dtype]
    if x.shape[1] % block:
        raise ValueError("partial quantization block")
    try:
        with np.errstate(over="raise", invalid="raise"):
            raw, restored = _pack(x, dtype)
    except FloatingPointError as exc:
        raise ValueError("unrepresentable expansion") from exc
    if len(raw) != x.size // block * size or not np.isfinite(restored).all():
        raise ValueError("invalid packed slice")
    restored = np.where(restored == 0, np.float32(0), restored).astype("<f4")
    return raw, restored


def write_slices(stream, layout, plan, parent, values):
    if plan != plan_growth(layout, plan.requested, plan.tensor_bytes):
        raise ValueError("stale growth plan")
    edits = {e.name: e for e in plan.extensions}
    if set(values) != set(edits) or layout.architecture != "qwen2":
        raise ValueError("expected complete Qwen2 expansion")
    stream.write(f"SLIE_FFN_V1 {parent} {plan.added_width}\n".encode("ascii"))
    stream.write(struct.pack("<I", plan.requested))
    errors = {}
    for name, tensor in layout.tensors.items():
        if name not in edits:
            continue
        edit = edits[name]
        v = np.asarray(values[name], dtype="<f4")
        if v.shape != (plan.requested, layout.hidden):
            raise ValueError(f"wrong expansion shape for {name}")
        rows = np.zeros((plan.added_width, layout.hidden), dtype="<f4")
        rows[:plan.requested] = v
        raw, expected = pack(rows if edit.axis else rows.T, tensor.dtype)
        if len(raw) != edit.added_bytes:
            raise ValueError("unexpected packed size")
        stream.write(f"{name} {len(raw)}\n".encode("ascii"))
        stream.write(hashlib.sha256(expected.tobytes()).digest())
        stream.write(raw)
        actual = (expected if edit.axis else expected.T)[:plan.requested]
        errors[name] = float(np.max(np.abs(actual.astype("f8") - v)))
    return errors


def export_slices(merger, model, parent, destination, layout, plan, values):
    """Always rebuild from the pinned original with the same capacity."""
    with tempfile.TemporaryFile() as stream:
        errors = write_slices(stream, layout, plan, parent, values)
        stream.seek(0)
        result = subprocess.run(
            [merger, "--grow-ffn", model, destination, parent, str(plan.added_width),
             str(plan.tensor_bytes), "--slices"],
            stdin=stream, check=True, stdout=subprocess.PIPE, text=True,
        )
    return result.stdout.strip(), errors
