"""Compare original Qwen Metal scratch and logits against a pre-reuse executable."""

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def capture(binary, root, fmt, rows, *, precision="fp16", gate=False, prompt=1025):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLIE_")}
    env.update(SLIE_METAL_COMPUTE=precision, SLIE_METAL_TENSOR="1", SLIE_METAL_FLASH="1",
               SLIE_METAL_MATMUL="1", SLIE_METAL_MEMORY="1", SLIE_METAL_MAPPED_WEIGHTS="1",
               SLIE_METAL_PREFILL_ROWS=str(rows), SLIE_BENCH_CONTEXT="1280",
               SLIE_BENCH_LOGITS=str(root / "prompt"), SLIE_BENCH_DECODE_LOGITS=str(root / "decode"))
    if gate:
        env["SLIE_METAL_TENSOR_GATE_128"] = "1"
    root.mkdir()
    run = subprocess.run([binary, "models/qwen.gguf", str(prompt), "3", "1", "--metal", fmt],
                         env=env, check=True, capture_output=True, text=True, timeout=90)
    if "SLIE memory mapped " not in run.stderr:
        raise AssertionError("mapping unavailable")
    dispatched = "SLIE tensor gate rows=128" in run.stderr
    if dispatched != (gate and fmt != "int4" and prompt >= 128 and min(prompt // 64 * 64, rows) % 128 == 0):
        raise AssertionError("unexpected tensor gate dispatch")
    sizes = re.findall(r"SLIE memory scratch payload=(\d+)", run.stderr)
    logits = [(root / key).read_bytes() for key in ("prompt", "decode")]
    if len(sizes) != 1 or any(len(data) != 151936 * 4 for data in logits):
        raise AssertionError("missing or ambiguous capture")
    return int(sizes[0]), logits


def check(before, after):
    with tempfile.TemporaryDirectory() as tmp:
        for fmt, rows in (("fp32", 256), ("fp32", 512), ("bf16", 512),
                          ("int8", 512), ("fp8_e4m3fn", 512), ("int4", 256)):
            case = Path(tmp) / f"{fmt}-{rows}"
            old, baseline = capture(before, case.with_suffix(".old"), fmt, rows)
            new, actual = capture(after, case.with_suffix(".new"), fmt, rows)
            if baseline != actual or old - new != rows * 896 * 4:
                raise AssertionError((fmt, rows, old, new, baseline == actual))
            print(fmt, rows, old, new, "exact", flush=True)


if __name__ == "__main__":
    check(*sys.argv[1:])
