"""Self-contained, CPU-only local checkpoints for sparse projection edits."""

import hashlib
import math
import os
import shutil
import struct
import tempfile
from pathlib import Path

from . import Engine
from .evaluation.engine import sha


def _payload(parent, layout, edits):
    candidates = layout.computation_graph().candidates
    if not edits or not set(edits) <= set(candidates):
        raise ValueError("expected supported projection edits")
    payload = bytearray(f"SLIE_SPARSE_V1 {parent} {len(edits)}\n".encode())
    remaining = 1 << 20
    for name, (source, expected) in sorted(edits.items()):
        size = math.prod(layout.tensors[name].shape) * 4
        if source.stat().st_size != size:
            raise ValueError("delta shape mismatch")
        entries = bytearray()
        count = offset = 0
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            while data := stream.read(1 << 20):
                digest.update(data)
                for index, (value,) in enumerate(
                    struct.iter_unpack("<f", data), offset
                ):
                    if value == 0:
                        continue
                    if count >= remaining or not math.isfinite(value):
                        raise ValueError("invalid or oversized sparse delta")
                    bits = struct.unpack("<I", struct.pack("<f", value))[0]
                    entries.extend(f"{index} {bits}\n".encode())
                    count += 1
                offset += len(data) // 4
        if offset * 4 != size or digest.hexdigest() != expected:
            raise ValueError("delta identity mismatch")
        payload.extend(f"{name} {count}\n".encode())
        payload.extend(entries)
        remaining -= count
    return bytes(payload)


def save(model, parent, edits, destination):
    """Write once. Edits map native names to (little-endian F32 delta path, SHA-256)."""
    return _save(
        model, parent, destination, lambda layout: _payload(parent, layout, edits)
    )


def save_factors(model, parent, edits, destination, *, budget):
    """Offline factor pack. The native reader applies the factors directly."""
    from .factor_plan import payload

    return _save(
        model,
        parent,
        destination,
        lambda layout: payload(parent, layout, edits, budget),
    )


def _save(model, parent, destination, encode):
    model, destination = Path(model), Path(destination)
    if (
        destination.suffix != ".sliepack"
        or model.suffix != ".gguf"
        or sha(model) != parent
    ):
        raise ValueError("expected pinned GGUF and .sliepack destination")
    if destination.exists():
        raise FileExistsError(destination)
    with Engine(model, slots=1024, concurrency=1, q8=True) as engine:
        payload = encode(engine.model_layout())
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "candidate.sliepack"
        with staged.open("xb") as out, model.open("rb") as source:
            out.write(
                struct.pack(
                    "<8sQ32s16x",
                    b"SLIEPK01",
                    os.fstat(source.fileno()).st_size,
                    hashlib.sha256(payload).digest(),
                )
            )
            shutil.copyfileobj(source, out, 1 << 20)
            out.write(payload)
            out.flush()
            os.fchmod(out.fileno(), 0o400)
            os.fsync(out.fileno())
        # Validate the embedded GGUF, parent digest, tensor bindings and values.
        with Engine(staged, slots=1024, concurrency=1, q8=True):
            pass
        identity = sha(staged)
        os.link(staged, destination)
        return identity
