"""Compare native 128-position gate with 64-position control on original Qwen."""

import sys
import tempfile
from pathlib import Path

from metal_scratch import capture


def check(binary):
    with tempfile.TemporaryDirectory() as tmp:
        for i, (precision, kv, prompt) in enumerate(
            (
                ("fp16", "fp32", 1025),
                ("bf16", "bf16", 320),
                ("fp16", "fp32", 64),
                ("fp16", "int4", 256),
            )
        ):
            case = Path(tmp) / str(i)
            args = {"precision": precision, "prompt": prompt}
            baseline = capture(binary, case.with_suffix(".base"), kv, 256, **args)
            actual = capture(
                binary, case.with_suffix(".wide"), kv, 256, gate=True, **args
            )
            if baseline != actual:
                raise AssertionError((precision, kv, prompt))
            print(precision, kv, prompt, baseline[0], "exact", flush=True)


if __name__ == "__main__":
    check(sys.argv[1])
