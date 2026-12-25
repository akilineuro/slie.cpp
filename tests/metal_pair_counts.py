"""Check Qwen projection dispatch accounting with and without tensor operations."""

import csv
import math
import os
import subprocess
import sys


def verify(rows, native):
    sizes = {
        "q5_tile_product64": 48,
        "q5_full_16_32": 48,
        "q5_full_16_64": 48,
        "q5_swiglu": 24,
        "q5_swiglu128": 24,
    }
    if native:
        sizes.update(tensor_linear=48, tensor_swiglu=24, tensor_swiglu128=24)
    for row in rows:
        if (row["type"], row["width"], row["rows"]) != ("Q5_0", "896", "4864"):
            continue
        expected = sizes.pop(row["kernel"])
        us = float(row["median_us"])
        ms = float(row["weighted_ms"])
        if (
            int(row["count"]) != expected
            or not 0 < us < math.inf
            or not math.isclose(ms, us * expected / 1000, rel_tol=1e-5)
        ):
            raise AssertionError(row)
    if sizes:
        raise AssertionError(sizes)


if __name__ == "__main__":
    for precision, native in (("fp16", False), ("fp16", True), ("bf16", True)):
        env = {k: v for k, v in os.environ.items() if not k.startswith("SLIE_")}
        env.update(SLIE_METAL_COMPUTE=precision, SLIE_METAL_MATMUL=str(int(native)))
        run = subprocess.run(
            [sys.argv[1], "models/qwen.gguf", "256"],
            env=env,
            text=True,
            capture_output=True,
            check=True,
            timeout=120,
        )
        verify(csv.DictReader(run.stdout.splitlines()), native)
        print(precision, "tensor" if native else "standard", "passed", flush=True)
        print(run.stderr, end="")
        print(run.stdout, end="", flush=True)
