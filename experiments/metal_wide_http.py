"""Counterbalanced loopback comparison at equal client count and KV capacity."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

OUT = Path("runs/metal-wide-01/http.json")
DRIVER = Path("experiments/http_load.py")
ORDER = (64,96,96,64)
MODEL = Path("models/qwen.gguf")


def digest(path):
    h = sha256()
    with open(path,"rb") as source:
        for block in iter(lambda:source.read(1 << 20),b""):
            h.update(block)
    return h.hexdigest()


def audit(rows):
    for width,row in zip(ORDER, rows, strict=True):
        final = row["final"]
        if not (row["backend"] == "metal" and row["kv_format"] == "bf16"
                and row["clients"] == 96 and row["requests"] == 192
                and row["active_limit"] == width and row["queue_limit"] == 96-width
                and final["hits"] == 96*64 and final["capacity"] == 64*193
                and 0 < final["peak_active"] <= width
                and (width == 64 or final["peak_active"] > 64)
                and final["resident"] == final["reserved"] == 64
                and not final["queued"] and not final["active"]):
            raise ValueError("inconsistent HTTP workload")
        print(width,final["peak_active"],row["first_event_ms"]["p95"],row["complete_ms"]["p95"],
              row["decoded_tokens_per_second"],row["within_budget"],row["response_digest"],flush=True)
    if len({row["response_digest"] for row in rows}) != 1:
        raise ValueError("response digests differ")


if __name__ == "__main__":
    if sys.argv[1:] not in (["run"],["audit"]):
        raise ValueError("expected run or audit")
    inputs = {str(path):digest(path) for path in
              (__file__,DRIVER,MODEL,os.environ["SLIE_LIBRARY"],"python/slie_cpp/server.py",
               "python/slie_cpp/__init__.py","python/slie_cpp/deployment.py")}
    inputs["threads"] = os.environ["SLIE_THREADS"]
    if sys.argv[1] == "run":
        if OUT.exists():
            raise ValueError("output exists")
        rows = []
        for width in ORDER:
            data = subprocess.check_output([sys.executable,DRIVER,"--model",MODEL,"--condition","baseline",
                "--backend","metal","--clients","96","--active",str(width),"--queue",str(96-width),
                "--rounds","2","--kv-format","bf16","--slots",str(64*193)],timeout=300)
            rows.append(json.loads(data))
        with OUT.open("x") as f:
            json.dump(dict(inputs=inputs,rows=rows),f,allow_nan=False)
    saved = json.loads(OUT.read_text())
    if saved["inputs"] != inputs:
        raise ValueError("input mismatch")
    audit(saved["rows"])
