"""Check every output-head factor against independent FP64 arithmetic."""
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


def verify(parent, child, output, amount, info):
    p, c, out = (f.read_bytes() for f in (parent, child, output))
    if not (p[:56] == c[:56] == out[:56] and len(p) == len(c) == len(out)
            and p[-32:] == c[88:120] == out[88:120]
            and all(sha256(d[:-32]).digest() == d[-32:] for d in (p, c, out))):
        raise AssertionError("invalid IDs, model or shape")
    recipe = f"scale-step-v1/{p[-32:].hex()}/{c[-32:].hex()}/{amount}\n".encode()
    if sha256(recipe).digest() != out[56:88] or info != dict(
            strength=str(amount), parent_id=p[-32:].hex(), source_id=c[-32:].hex(),
            adapter_id=out[-32:].hex(), recipe_id=out[56:88].hex()):
        raise AssertionError("invalid recipe or report")
    pairs = zip(*(struct.iter_unpack("<f", d[120:-32]) for d in (p, c)), strict=True)
    expected = b"".join(struct.pack("<f", (a*(1000-amount) + b*amount)/1000)
                        for (a,), (b,) in pairs)
    if expected != out[120:-32] or expected in (p[120:-32], c[120:-32]):
        raise AssertionError("incorrect factors")


def test(trainer, scale, model, root):
    p, c, bad = (root/name for name in ("parent", "child", "bad"))
    for path, flags in [(p, []), (c, ["--parent", p])]:
        subprocess.run([trainer, model, path, "--epochs", "1", *flags], check=True,
                       input=b"2 9707 11 17\n", stdout=subprocess.PIPE, timeout=60)
    before = (p.read_bytes(), c.read_bytes())

    def reject(a, b, out, amount):
        r = subprocess.run([scale, model, a, b, out, amount], capture_output=True, timeout=30)
        if r.returncode != 1 or r.stdout or not r.stderr:
            raise AssertionError("unexpected success or invalid error")

    for amount in ("", "0", "-1", "1000", "23x", "0.5", "4294967296"):
        reject(p, c, bad, amount)
    for amount in (1, 333, 500, 999):
        out = root/str(amount)
        data = subprocess.check_output([scale, model, p, c, out, str(amount)], text=True, timeout=30)
        verify(p, c, out, amount, dict(row.split("\t") for row in data.splitlines()))
    saved = out.read_bytes()
    for dest in (p, c, out):
        reject(p, c, dest, "500")
    reject(c, p, bad, "500")
    reject(p, p, bad, "500")
    other = root/"other"
    other.write_bytes(before[1][:-1])
    reject(p, other, bad, "500")
    same = before[1][:120] + before[0][120:-32]
    other.write_bytes(same + sha256(same).digest())
    reject(p, other, bad, "500")
    if bad.exists() or saved != out.read_bytes() or before != (p.read_bytes(), c.read_bytes()):
        raise AssertionError("unexpected output or changed input")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        test(*sys.argv[1:], Path(tmp))
