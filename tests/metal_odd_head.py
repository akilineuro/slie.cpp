"""Compare every final prompt and decode logit on either side of a 64-row join."""

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def capture(directory, length, storage, compute, enabled):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLIE_")}
    prompt, decode = (
        directory / f"{enabled}-{stage}" for stage in ("prompt", "decode")
    )
    env.update(
        SLIE_METAL_COMPUTE=compute,
        SLIE_METAL_FLASH="1",
        SLIE_METAL_TENSOR="1",
        SLIE_METAL_MATMUL="1",
        SLIE_METAL_ODD_HEAD=str(enabled),
        SLIE_BENCH_CONTEXT="512",
        SLIE_BENCH_LOGITS=str(prompt),
        SLIE_BENCH_DECODE_LOGITS=str(decode),
    )
    subprocess.run(
        [
            "build-context/slie-bench",
            "models/qwen.gguf",
            str(length),
            "3",
            "1",
            "--metal",
            storage,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        env=env,
        timeout=90,
    )
    rows = []
    for path in (prompt, decode):
        values = np.fromfile(path, "<f4")
        path.unlink()
        if values.size != 151936 or not np.isfinite(values).all():
            raise AssertionError("invalid output capture")
        rows.append(values.tobytes())
    return rows


if __name__ == "__main__":
    cases = [(n, "fp32", "fp16") for n in (32, 64, 96, 128, 257, 320)]
    cases += [(192, fmt, "fp16") for fmt in ("bf16", "int8", "fp8_e4m3fn", "int4")]
    cases += [(192, "fp32", "bf16")]
    with tempfile.TemporaryDirectory() as root:
        for case in cases:
            before, after = (capture(Path(root), *case, enabled) for enabled in (0, 1))
            if before != after:
                raise AssertionError(case)
            print(*case, "exact", flush=True)
