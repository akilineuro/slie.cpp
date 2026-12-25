"""Four concurrent Qwen requests under a fixed one-page-per-request schedule."""

import hashlib
import json
import os
import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha

from benchmarks.paged_metal import MODEL, PIN, WATCH

WORDS = (" test", " blue", " apple", " world")


def trial(engine, shared, cached, wide):
    prompts = [" hello" * shared + w * 1024 for w in WORDS]
    before = engine.metal_dispatch_profile(True, gate_width=True)
    base = engine.stats()
    start = time.perf_counter_ns()
    keys = [engine.submit(prompt, 4) for prompt in prompts]
    ticks = (shared + 1024 - cached) // 64
    for tick in range(ticks):
        events = engine.tick(watch=WATCH)
        if events and tick + 1 != ticks:
            raise AssertionError("early first token")
    ms = (time.perf_counter_ns() - start) / 1e6
    after = engine.metal_dispatch_profile(False, gate_width=True)
    delta = {k: v - before[k] for k, v in after.items()}
    count = ticks * 24
    if (
        delta["tensor_swiglu"] != count
        or delta["tensor_swiglu128"] != count * wide
        or delta["commands"] != ticks
        or delta["missing"]
        or not delta["gpu_ns"]
    ):
        raise AssertionError(delta)
    scores = []
    for step in range(4):
        if step:
            events = engine.tick(watch=WATCH)
        if [e.id for e in events] != keys or any(
            e.cached_tokens != cached
            or e.prompt_tokens != shared + 1024
            or len(e.logits) != len(WATCH)
            or e.generated != step + 1
            or e.finish != ("length" if step == 3 else None)
            for e in events
        ):
            raise AssertionError("wrong stream or prefix")
        scores.append([(e.token, e.logits) for e in events])
    if engine.metal_dispatch_profile(False) != {
        k: v for k, v in after.items() if k != "tensor_swiglu128"
    }:
        raise AssertionError("legacy counters diverged or profiling did not stop")
    stats = engine.stats()
    if (
        stats["hits"] - base["hits"] != 4 * cached
        or stats["reserved"] != cached
        or stats["resident"] != cached
        or stats["active"]
        or stats["queued"]
        or stats["pending_prefill"]
    ):
        raise AssertionError("cache accounting")
    return {
        "ttft_ms": ms,
        "gpu_ms": delta["gpu_ns"] / 1e6,
        "ticks": ticks,
        "gates": count,
        "wide": delta["tensor_swiglu128"],
        "hits": 4 * cached,
        "resident": stats["resident"],
        "capacity": stats["capacity"],
        "bytes_per_token": stats["bytes_per_token"],
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "digest": hashlib.sha256(
            json.dumps(scores, allow_nan=False).encode()
        ).hexdigest(),
    }


def worker(wide):
    for cached in (0, 1024):
        with Engine(
            MODEL,
            backend="metal",
            concurrency=4,
            slots=8448,
            kv_format="fp32",
            public_prefix=" hello" * cached,
            metal_prefill_pages=1,
        ) as engine:
            for shared in (0, 1024) if not cached else (1024,):
                trial(engine, shared, cached, wide)
                for _ in range(3):
                    result = trial(engine, shared, cached, wide)
                    print(
                        json.dumps({"prefix": shared, "cached": cached, **result}),
                        flush=True,
                    )


def gate_environment(lib, wide):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLIE_")}
    env.update(
        SLIE_LIBRARY=str(lib),
        SLIE_METAL_COMPUTE="fp16",
        SLIE_METAL_FLASH="1",
        SLIE_METAL_TENSOR="1",
        SLIE_METAL_MATMUL="1",
        SLIE_METAL_TENSOR_GATE_128=str(wide),
        SLIE_METAL_MEMORY="1",
        SLIE_METAL_MAPPED_WEIGHTS="1",
    )
    return env


def run(root):
    lib = Path(os.environ["SLIE_LIBRARY"]).resolve()
    original = sha(lib)
    if sha(MODEL) != PIN:
        raise ValueError("wrong checkpoint")
    root.mkdir()
    rows = []
    scratch = None
    for i, wide in enumerate((0, 1, 1, 0)):
        env = gate_environment(lib, wide)
        base = root / f"pass-{i}"
        with (
            base.with_suffix(".jsonl").open("x") as out,
            base.with_suffix(".log").open("x") as log,
        ):
            subprocess.run(
                [sys.executable, "-m", "benchmarks.paged_gate", "--worker", str(wide)],
                env=env,
                stdout=out,
                stderr=log,
                check=True,
                timeout=180,
            )
        log = base.with_suffix(".log").read_text()
        if log.count("SLIE memory mapped ") != 2:
            raise AssertionError("mapping unavailable")
        sizes = sorted(map(int, re.findall(r"SLIE memory scratch payload=(\d+)", log)))
        if not sizes or (scratch is not None and sizes != scratch):
            raise AssertionError("scratch allocation changed")
        scratch = sizes
        samples = list(
            map(json.loads, base.with_suffix(".jsonl").read_text().splitlines())
        )
        if [(s["prefix"], s["cached"]) for s in samples] != [(0, 0)] * 3 + [
            (1024, 0)
        ] * 3 + [(1024, 1024)] * 3:
            raise AssertionError("incomplete trial")
        if any(s["capacity"] != 8448 or s["bytes_per_token"] != 24576 for s in samples):
            raise AssertionError("cache configuration changed")
        rows.extend((wide, s) for s in samples)
        print("pass", i, "gate", 128 if wide else 64, flush=True)
    if sha(lib) != original or sha(MODEL) != PIN:
        raise AssertionError("input changed")
    summary = []
    for prefix in (0, 1024):
        if len({s["digest"] for _, s in rows if s["prefix"] == prefix}) != 1:
            raise AssertionError("score drift")
        for cached in (0, 1024) if prefix else (0,):
            for flag in (0, 1):
                group = [
                    s
                    for w, s in rows
                    if w == flag and s["prefix"] == prefix and s["cached"] == cached
                ]
                summary.append(
                    {
                        "prefix": prefix,
                        "cached": cached,
                        "gate": 128 if flag else 64,
                        "median_ms": statistics.median(s["ttft_ms"] for s in group),
                        "median_gpu_ms": statistics.median(s["gpu_ms"] for s in group),
                        "process_peak_mib": max(s["peak_mib"] for s in group),
                    }
                )
    report = {
        "scratch_samples": scratch,
        "library": original,
        "model": PIN,
        "summary": summary,
    }
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(int(sys.argv[2]))
    else:
        run(Path(sys.argv[1]))
