"""Check the actual sparse factors of a debugger-selected output adapter."""

import hashlib
import math
import struct


def selected_weights(path, digest, layout, targets, count):
    data = path.read_bytes()
    if (
        len(data) < 152
        or data[-32:].hex() != digest
        or hashlib.sha256(data[:-32]).hexdigest() != digest
        or data[88:120] != bytes(32)
    ):
        raise ValueError("unexpected adapter identity or parent")
    tag, width, vocab, rank, scale = struct.unpack_from("<8sIIIf", data)
    if (
        (width, vocab) != (layout.hidden, layout.vocab)
        or not 1 <= rank <= 32
        or scale != rank
        or tag != (b"SLIEPOS1" if rank == 1 else b"SLIEPOS2")
        or len(data) != 152 + 4 * rank * (width + vocab)
    ):
        raise ValueError("incompatible debugger output")
    rows = [None] * rank
    for i, (value,) in enumerate(
        struct.iter_unpack("<f", memoryview(data)[120 + 4 * rank * width : -32])
    ):
        if value == 0:
            continue
        row, k = divmod(i, rank)
        if value != 1 or rows[k] is not None or row not in targets:
            raise ValueError("unapproved output row")
        rows[k] = row
    if None in rows or len(set(rows)) != rank:
        raise ValueError("missing or duplicate output row")
    result = {}
    for k, row in enumerate(rows):
        weights = struct.unpack_from(f"<{width}f", data, 120 + 4 * k * width)
        indices = [j for j, v in enumerate(weights) if v != 0]
        if not 0 < len(indices) < width or not all(map(math.isfinite, weights)):
            raise ValueError("invalid or dense update")
        result[row] = indices
    if sum(map(len, result.values())) != count:
        raise ValueError("inconsistent selected weight count")
    return result
