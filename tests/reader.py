"""Generate fixtures independently of the native reader."""
from pathlib import Path
from struct import pack
import subprocess
import sys
import tempfile

exe = sys.argv[1]


def string(value):
    return pack("<Q", len(value)) + value


def tensor(name=b"test", shape=(256, 2), kind=12, offset=0):
    return (string(name) + pack("<I", len(shape)) +
            b"".join(pack("<Q", d) for d in shape) + pack("<IQ", kind, offset))


def fixture(*tensors, version=3, alignment=64, data=288):
    metadata = (string(b"general.alignment") + pack("<II", 4, alignment) +
                string(b"tokens") + pack("<IIQ", 9, 8, 2) + string(b"a") + string(b"bc"))
    header = pack("<4sIQQ", b"GGUF", version, len(tensors), 2) + metadata + b"".join(tensors)
    return header + bytes(-len(header) % 64 + data)


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "test.gguf"

    def run(raw, *args, valid=True):
        path.write_bytes(raw)
        p = subprocess.run([exe, "inspect", path, *args], capture_output=True, text=True)
        assert p.returncode == (0 if valid else 1), (p.returncode, p.stdout, p.stderr)
        if not valid:
            assert p.stderr.startswith("slie:") and "runtime error:" not in p.stderr
        return p.stdout

    good = fixture(tensor())
    assert "test\tQ4_K\t256x2\t512\t" in run(good, "--tensors", "tes")
    assert "tokens\tarray[2]" in run(good, "--metadata")
    assert "GGUF v2" in run(fixture(tensor(), version=2))
    assert "Tensors: 0" in run(fixture())
    for bad in [b"", b"oops" + good[4:], good[:33], good[:-1],
                fixture(tensor(), version=4), fixture(tensor(), alignment=12),
                fixture(tensor(kind=999)), fixture(tensor(shape=(127,))),
                fixture(tensor(shape=())), fixture(tensor(shape=(0,))),
                fixture(tensor(shape=(2**63, 4))), fixture(tensor(offset=1)),
                fixture(tensor(offset=2**64-64)), fixture(tensor(), tensor()),
                fixture(tensor(), tensor(name=b"other"))]:
        run(bad, valid=False)

    def weights(blob, *args, valid=True):
        path.write_bytes(blob)
        result = subprocess.run([exe, "weights", path, *args], capture_output=True, text=True)
        if not valid:
            assert result.returncode == 1 and result.stderr.startswith("slie:"), result
            return
        assert result.returncode == 0, result
        return [(int(i), float(x)) for i, x in
                (line.split() for line in result.stdout.splitlines()[1:])]

    floats = fixture(tensor(shape=(3,), kind=0), data=0) + pack("<3f", 2, -3, 4)
    assert weights(floats, "test", "1") == [(1, -3), (2, 4)]
    bf16 = fixture(tensor(shape=(4,), kind=30), data=0) + pack("<4H", 0, 0x3f80, 0xc020, 0x3f81)
    assert weights(bf16, "test", "1") == [(1, 1), (2, -2.5), (3, 1.0078125)]
    halves = fixture(tensor(shape=(3,), kind=1), data=0) + pack("<3e", 0.25, -1, 2**-24)
    assert weights(halves, "test", "0", "2") == [(0, .25), (1, -1)]
    assert abs(weights(halves, "test", "2")[0][1] - 2**-24) < 1e-15
    q8 = fixture(tensor(shape=(64,), kind=8), data=0)
    q8 += pack("<e", .5) + bytes([254])*32 + pack("<e", 2) + bytes([3])*32
    assert weights(q8, "test", "31", "2") == [(31, -1), (32, 6)]
    for kind, width, size in [(6, 32, 22), (12, 256, 144), (14, 256, 210)]:
        zero = fixture(tensor(shape=(width,), kind=kind), data=size)
        assert weights(zero, "test", str(width-1)) == [(width-1, 0)]
    for args in [("missing",), ("test", "-1"), ("test", "1x"), ("test", "3"),
                 ("test", "2", "2"), ("test", "0", "0"), ("test", "0", "65537")]:
        weights(floats, *args, valid=False)
    weights(fixture(tensor(kind=2), data=288), "test", valid=False)
