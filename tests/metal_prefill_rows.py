"""Local integration test for Metal tensor prefill, with the original Qwen fixture."""

import os
import subprocess
import tempfile
from pathlib import Path


def main():
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLIE_")}
    env.update(
        SLIE_METAL_COMPUTE="fp16",
        SLIE_METAL_FLASH="1",
        SLIE_METAL_TENSOR="1",
        SLIE_METAL_MATMUL="1",
        SLIE_BENCH_CONTEXT="1280",
    )
    with tempfile.TemporaryDirectory() as root:
        for fmt in ("fp32", "bf16", "int8", "int4", "fp8_e4m3fn"):
            for width in (256, 512, 1024):
                paths = [
                    Path(root) / f"{fmt}-{width}-{stage}"
                    for stage in ("prompt", "decode")
                ]
                env.update(
                    SLIE_METAL_PREFILL_ROWS=str(width),
                    SLIE_BENCH_LOGITS=str(paths[0]),
                    SLIE_BENCH_DECODE_LOGITS=str(paths[1]),
                )
                cmd = [
                    "build-context/slie-bench",
                    "models/qwen.gguf",
                    "1025",
                    "3",
                    "1",
                    "--metal",
                    fmt,
                ]
                subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
                result = [path.read_bytes() for path in paths]
                if any(len(data) != 151936 * 4 for data in result):
                    raise AssertionError("invalid capture")
                if width == 256:
                    original = result
                elif original != result:
                    raise AssertionError((fmt, width))
            print(fmt, "exact", flush=True)
        for key, value in (
            ("SLIE_METAL_PREFILL_ROWS", "513"),
            ("SLIE_BENCH_CONTEXT", "1027"),
        ):
            bad = {**env, key: value}
            bad.pop("SLIE_BENCH_LOGITS")
            bad.pop("SLIE_BENCH_DECODE_LOGITS")
            if not subprocess.run(cmd, env=bad, check=False).returncode:
                raise AssertionError(key)


if __name__ == "__main__":
    main()
