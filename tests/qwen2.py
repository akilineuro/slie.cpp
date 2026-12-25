"""A one-block F32 Qwen2 fixture with deliberately distinct embedding and output rows."""
from gguf_fixture import string, fixture
from pathlib import Path
from struct import pack
import subprocess
import sys
import tempfile


with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "tiny.gguf"

    def run(data, *ids, error=None):
        path.write_bytes(data)
        cmd = "embed" if ids else "validate"
        p = subprocess.run([sys.argv[1], cmd, path, *ids], capture_output=True, text=True)
        if error:
            assert p.returncode == 1 and error in p.stderr and not p.stdout, p
        else:
            assert p.returncode == 0, p
        return p.stdout

    for tied in (False, True):
        data = fixture(tied=tied)
        assert ("tied" if tied else "separate") in run(data)
        rows = run(data, "2", "0", "2").splitlines()
        assert rows == ["2\t8\t9\t10\t11", "0\t0\t1\t2\t3", "2\t8\t9\t10\t11"]
    run(fixture(reshape={"token_embd.weight": (4,3,1,1), "output_norm.weight": (4,1,1,1)}))
    run(fixture(reshape={"token_embd.weight": (4,3,1,2)}), error="token_embd.weight")
    for bad in ("3", "4294967296", "-1", "xy"):
        run(data, "0", bad, error="slie:")
    run(fixture(drop="blk.0.attn_k.bias"), error="missing tensor")
    run(fixture(rename="blk.1.ffn_norm.weight"), error="unexpected tensor")
    for name, shape in [("token_embd.weight", (4, 2)), ("output.weight", (3, 4)),
                        ("blk.0.ffn_down.weight", (4, 6)), ("blk.0.attn_v.weight", (4, 4))]:
        run(fixture(reshape={name: shape}), error=name)
    for key, val, reason in [
        ("general.architecture", pack("<I", 8)+string("other"), "general.architecture"),
        ("qwen2.attention.head_count", pack("<II", 4, 3), "head dimensions"),
        ("qwen2.attention.head_count_kv", pack("<II", 4, 0), "zero"),
        ("qwen2.embedding_length", pack("<I", 8)+string("4"), "wrong metadata type"),
        ("qwen2.attention.layer_norm_rms_epsilon", pack("<If", 6, float("nan")), "RMS"),
        ("tokenizer.ggml.eos_token_id", pack("<II", 4, 3), "out-of-range"),
    ]:
        run(fixture(overrides={key: val}), error=reason)

    # Every non-embedding fixture tensor is filled with -1, including biases.
    path.write_bytes(fixture())
    cmd = [sys.argv[1], "activations", path, "1"]
    rows = subprocess.check_output(cmd + ["--full"], text=True).splitlines()
    assert rows[0] == "stage\tindex\tvalue"
    stages = {}
    for row in rows[1:]:
        stage, index, value = row.split()
        values = stages.setdefault(stage, [])
        assert int(index) == len(values)
        values.append(float(value))
    assert stages["embedding"] == [4, 5, 6, 7]
    denom = (31.5 + 1e-6)**0.5
    assert all(abs(a+b/denom) < 1e-6 for a,b in zip(stages["blk.0.attn_norm"], [4,5,6,7], strict=True))
    for stage, count in [("query",4), ("key",2), ("value",2)]:
        values = stages["blk.0." + stage]
        assert len(values) == count and all(abs(v - (22/denom-1)) < 1e-6 for v in values)
    summary = subprocess.check_output(cmd, text=True).splitlines()
    assert len(summary) == 6 and summary[1].startswith("embedding\t4\t4\t7\t5.5\t")
    assert subprocess.run([sys.argv[1],"activations",path,"3"],capture_output=True).returncode == 1
