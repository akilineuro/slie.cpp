"""Synthetic GGUF matrices for the standalone CPU projection test."""
from pathlib import Path
import random
from struct import pack
import subprocess
import sys
import tempfile

from gguf_fixture import string


def fixture():
    rng = random.Random(17)
    extra = (33, 511, 512, 513)
    small_rows = {2: 3, 4: 4, 6: 5, 7: 6, 128: 67}
    total = 12 + len(extra) + 2*len(small_rows)
    header = bytearray(pack("<4sIQQ", b"GGUF", 3, total, 0))
    payload = bytearray()
    for kind in (6, 8, 12, 14):
        sizes = (1, 3, 5) + (extra if kind == 6 else ())
        if kind in (6, 8):
            sizes += tuple(small_rows)
        for blocks in sizes:
            width = blocks * (32 if kind in (6, 8) else 256)
            payload.extend(bytes(-len(payload) % 32))
            rows = small_rows.get(blocks, 67 if blocks in (5, 33) else 7)
            header.extend(string(f"w{kind}_{blocks}") +
                          pack("<IQQIQ", 2, width, rows, kind, len(payload)))
            for i in range(rows * blocks):
                scale = pack("<e", -.5 if i % 2 else .25)
                if kind in (6, 8):
                    # Distinct scale in each SIMD lane, with alternating signs.
                    scale = pack("<e", (.25, -.5, .125, -1.)[(i // blocks + i % blocks) % 4])
                    payload.extend(scale + rng.randbytes(20 if kind == 6 else 32))
                elif blocks == 1 and i == 0:
                    # Q4_K maximum scales, minima and codes. Q6_K minimum
                    # signed subscale (-128) and minimum decoded code (-32).
                    if kind == 12:
                        payload.extend(scale + scale + b"\xff"*140)
                    else:
                        payload.extend(bytes(192) + b"\x80"*16 + scale)
                elif kind == 12:
                    payload.extend(scale + pack("<e", .25) + rng.randbytes(140))
                else:
                    payload.extend(rng.randbytes(208) + scale)
    return header + bytes(-len(header) % 32) + payload


with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "tiles.gguf"
    path.write_bytes(fixture())
    subprocess.run([sys.argv[1], path], check=True)
