"""Check full-window GPU stage profiles against uninstrumented Qwen captures."""

import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

STAGES = ("qkv", "attention", "output", "gate_up", "down")


def check(binary, reference, output):
    output.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLIE_")}
    env.update(
        SLIE_METAL_COMPUTE="fp16",
        SLIE_METAL_TENSOR="1",
        SLIE_METAL_FLASH="1",
        SLIE_METAL_MATMUL="1",
        SLIE_METAL_MAPPED_WEIGHTS="1",
        SLIE_METAL_PREFILL_ROWS="256",
        SLIE_BENCH_CONTEXT="4352",
        SLIE_BENCH_LOGITS=str(output / "prompt"),
        SLIE_BENCH_DECODE_LOGITS=str(output / "decode"),
        SLIE_METAL_STAGES="all",
    )
    result = subprocess.run(
        [binary, "models/qwen.gguf", "4096", "16", "3", "--metal", "fp32"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        timeout=180,
    )
    (output / "profile.log").write_text(result.stderr)
    rows = [
        dict(item.split("=") for item in line.split()[3:])
        for line in result.stderr.splitlines()
        if line.startswith("Metal stages ms ")
    ]
    if len(rows) != 64:
        raise AssertionError("expected warmup and three full profiles")
    for i, row in enumerate(rows):
        if int(row["context"]) != 256 * (1 + i % 16) or int(row["rows"]) != 256:
            raise AssertionError("skipped or repeated window")
        if not all(0 < float(row[k]) < math.inf for k in STAGES):
            raise AssertionError("invalid GPU timing")
    for stage in ("prompt", "decode"):
        data = (output / stage).read_bytes()
        if (
            len(data) != 151936 * 4
            or data != reference.with_suffix("." + stage).read_bytes()
        ):
            raise AssertionError("profiling changed logits")
    totals = [
        {k: sum(float(r[k]) for r in rows[i : i + 16]) for k in STAGES}
        for i in (16, 32, 48)
    ]
    medians = {k: statistics.median(row[k] for row in totals) for k in STAGES}
    print(
        json.dumps({"totals_ms": totals, "median_ms": medians, "exact": True}, indent=2)
    )


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
