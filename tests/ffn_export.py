"""Check expansion and refusal paths without downloaded model dependencies."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
from struct import pack, unpack_from

from dense_fixture import fixture as llama
from gguf_fixture import fixture as qwen, string


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(base, arch, layers, hidden, width):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src, dst = root / "original", root / "new"
        src.write_bytes(base)
        sha = digest(base)
        extra = 3
        cost = layers * 3 * hidden * extra * 4

        def run(parent, units, growth, valid=False):
            result = subprocess.run(
                [sys.argv[1], "--grow-ffn", src, dst, parent, str(units), str(growth)],
                capture_output=True, timeout=10,
            )
            if (result.returncode == 0) != valid:
                raise AssertionError(result.stderr)
            if src.read_bytes() != base or list(root.glob(".slie-merge-*")):
                raise AssertionError("modified parent or leaked staging file")
            return result.stdout.decode().strip()

        for args in (("0" * 64, extra, cost), (sha, 0, 0), (sha, -1, cost),
                     (sha, 2**32-1, cost), (sha, extra, cost-1), (sha, extra, cost+1)):
            run(*args)
            if dst.exists():
                raise AssertionError("failed request produced output")
        child = run(sha, extra, cost, valid=True)
        data = dst.read_bytes()
        run(sha, extra, cost)
        if digest(data) != child or dst.read_bytes() != data:
            raise AssertionError("wrong digest or replaced destination")
        if string(arch + ".feed_forward_length") + pack("<II", 4, width+extra) not in data:
            raise AssertionError("wrong metadata")

        def rows(blob, name, cols, count):
            # The fixtures put all tensors in directory order and use 32-byte alignment.
            last = f"blk.{layers-1}.ffn_down.weight" if arch == "llama" else "output.weight"
            marker = string(last)
            end = blob.index(marker) + len(marker) + 32
            start = (end + 31) // 32 * 32
            marker = string(name)
            rank, x, y, kind, offset = unpack_from("<IQQIQ", blob, blob.index(marker)+len(marker))
            if (rank, x, y, kind) != (2, cols, count, 0):
                raise AssertionError("wrong directory entry")
            return [blob[start+offset+i*cols*4:start+offset+(i+1)*cols*4] for i in range(count)]

        for i in range(layers):
            for kind in ("gate", "up", "down"):
                name = f"blk.{i}.ffn_{kind}.weight"
                if kind == "down":
                    expected = [r + bytes(4 * extra) for r in rows(base, name, width, hidden)]
                    got = rows(data, name, width+extra, hidden)
                else:
                    expected = rows(base, name, hidden, width) + [bytes(hidden*4)] * extra
                    got = rows(data, name, hidden, width+extra)
                if expected != got:
                    raise AssertionError(name)


check(qwen(), "qwen2", 1, 4, 6)
check(llama(tied=True), "llama", 2, 32, 64)


def check_stream():
    data = qwen()
    parent = digest(data)
    header = f"SLIE_FFN_V1 {parent} 3\n".encode() + pack("<I", 2)

    def payload(pad=0., value=0.5):
        result = header
        for part in ("down", "gate", "up"):
            vals = [value, -1., pad]*4 if part == "down" else [value]*4 + [-1.]*4 + [pad]*4
            raw = pack("<12f", *vals)
            result += f"blk.0.ffn_{part}.weight 48\n".encode()
            result += hashlib.sha256(raw).digest() + raw
        return result

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src, dst = root/"original", root/"result"
        src.write_bytes(data)
        valid = payload()
        for content in (b"", valid[:-1], valid+b"x", valid.replace(b"gate", b"down"),
                        valid.replace(parent.encode(), b"0"*64), payload(0.1),
                        payload(value=float("inf")), valid[:-8]+pack("<ff", 2., 0.), valid):
            result = subprocess.run(
                [sys.argv[1], "--grow-ffn", src, dst, parent, "3", "144", "--slices"],
                input=content, capture_output=True, timeout=10,
            )
            if (result.returncode == 0) != (content == valid) or dst.exists() != (content == valid):
                raise AssertionError(result.stderr)
            if src.read_bytes() != data or list(root.glob(".slie-merge-*")):
                raise AssertionError("source mutation or staging leak")
        if digest(dst.read_bytes()) != result.stdout.decode().strip():
            raise AssertionError("streamed output identity")


check_stream()
