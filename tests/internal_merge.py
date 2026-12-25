"""Exercise the internal GGUF merge boundary with a tiny independent model."""

import subprocess
import sys
import tempfile
from pathlib import Path
from struct import pack, unpack

from gguf_fixture import fixture

bridge = sys.argv[1]
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    model = root / "base"
    model.write_bytes(fixture())
    edits = root / "edits"
    edits.mkdir()
    a = edits / "blk.0.attn_v.weight.bin"
    b = edits / "blk.0.ffn_down.weight.bin"
    a.write_bytes(pack("<8f", 2, *([0] * 7)))
    b.write_bytes(pack("<24f", *([0] * 23), 3))
    dest = root / "candidate"

    def reject(*args):
        assert subprocess.run(
            [bridge, model, edits, dest, *args], capture_output=True, check=False
        ).returncode
        assert not list(root.glob(".slie-merge-*"))

    reject()
    subprocess.run([bridge, model, edits, dest, "--internal"], check=True)
    reject("--internal")
    subprocess.run([bridge, dest, root / "dump"], check=True)
    assert unpack("<8f", (root / "dump" / a.name).read_bytes()) == (1.0,) + (-1.0,) * 7
    assert unpack("<24f", (root / "dump" / b.name).read_bytes()) == (-1.0,) * 23 + (
        2.0,
    )
    dest.unlink()
    b.write_bytes(pack("<24f", float("nan"), *([0] * 23)))
    reject("--internal")
    b.unlink()
    (edits / "output.weight.bin").write_bytes(bytes(48))
    reject("--internal")
    assert not dest.exists() and model.read_bytes() == fixture()
