"""No external model dependencies. Check the offline FP32 bridge and refusal paths."""

import hashlib
import subprocess
import sys
import tempfile
from math import prod
from pathlib import Path
from struct import pack

from dense_fixture import fixture
from gguf_fixture import fixture as qwen

bridge = sys.argv[1]
edit = "blk.0.attn_v.weight 7 0.25"


def check(data, rows=edit, *, valid=False, count=1, stale=False, existing=False):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model, plan, out = [root / item for item in ("base", "plan", "out")]
        model.write_bytes(data)
        parent = "0" * 64 if stale else hashlib.sha256(data).hexdigest()
        plan.write_text(f"SLIE_F32_V1 {parent} {count}\n{rows}\n")
        if existing:
            out.write_bytes(b"keep")
        result = subprocess.run(
            [bridge, model, plan, out, "--offline-f32"],
            check=False,
            capture_output=True,
            timeout=10,
        )
        assert model.read_bytes() == data and not list(root.glob(".slie-merge-*"))
        if valid:
            assert result.returncode == 0, result.stderr
            candidate = out.read_bytes()
            assert len(candidate) == len(data) and candidate != data
            assert (
                result.stdout.decode().strip() == hashlib.sha256(candidate).hexdigest()
            )
        else:
            assert result.returncode > 0 and result.stderr and not result.stdout, rows
            assert out.read_bytes() == b"keep" if existing else not out.exists()


for base in (fixture, qwen):
    for tied in (True, False):
        check(base(tied=tied), valid=True)
    data = base()
    for row in (
        "output.weight 0 1",
        "token_embd.weight 1 1",
        "blk.0.ffn_norm.weight 0 1",
        "blk.0.attn_k.weight -1 1",
        "blk.0.attn_q.weight 0-1",
        "blk.0.ffn_gate.weight 999999 1",
        edit + " extra",
        edit + "\n" + edit,
        edit.replace("0.25", "nan"),
        edit.replace("0.25", "0"),
        edit.replace("0.25", "1e-30"),
        edit.replace("0.25", "inf"),
    ):
        check(data, row)
    check(data, edit + "\n" + edit, count=2)
    check(data, count=0)
    check(data, count=2)
    check(data, count=1048577)
    check(data, existing=True)
    check(data, stale=True)
check(qwen(), "blk.0.attn_v.bias 0 1")
check(fixture(drop="blk.1.attn_k.weight"))
check(
    fixture(
        encode=lambda n, d: (
            (1, bytes(2 * prod(d))) if len(d) == 2 else (0, bytes(4 * prod(d)))
        )
    )
)
check(
    fixture(
        encode=lambda n, d: (
            0,
            pack("<f", float("nan") if n == "output.weight" else 1) * prod(d),
        )
    )
)
check(
    fixture(encode=lambda n, d: (0, pack("<f", 3e38) * prod(d))),
    edit.replace("0.25", "3e38"),
)
