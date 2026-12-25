"""Local Q8 binary probe smoke test using the pinned Qwen fixture."""

import math
import subprocess
import sys
from array import array
from pathlib import Path


def check(build, model):
    command = [build / "slie-logit-probe", model]
    for payload in (
        b"",
        b"\n",
        b"0 x\n",
        b"-1\n",
        b"151936\n",
        b"9 " * 513,
        b"18446744073709551616",
    ):
        p = subprocess.run(command, input=payload, capture_output=True, check=False)
        if p.returncode != 1 or p.stdout:
            raise AssertionError("accepted invalid prefix")
    data = subprocess.check_output(command, input=b"42 138 27\n16\n42 138 27")
    rows = array("f", data)
    if (
        len(rows) != 3 * 151936
        or not all(map(math.isfinite, rows))
        or rows[:151936] != rows[-151936:]
    ):
        raise AssertionError("unexpected sequence output")
    actual = max(range(151936), key=rows.__getitem__)
    result = subprocess.check_output(
        [build / "slie", "score", model, "--batch-ids", "--details", "--q8"],
        input="3 42 138 27 1\n",
        text=True,
    )
    if int(result.splitlines()[1].split()[3]) != actual:
        raise AssertionError("native top token disagreement")
    print("Q8 probe input checks, reset and winner parity passed")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
