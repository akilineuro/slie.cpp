"""Isolated native serving trials. Use a separate process per scratch configuration."""

import argparse
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha

MODEL = Path("models/qwen.gguf")
PIN = "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32"
WATCH = tuple(i * 4703 for i in range(32))


def trial(engine, prefix, tail):
    prompt = " hello" * prefix + " test" * tail
    before = engine.metal_command_times(True)
    t = time.perf_counter_ns()
    job = engine.submit(prompt, 4)
    ticks = 0
    events = []
    while not events:
        events = engine.tick(watch=WATCH)
        ticks += 1
        if ticks > tail + 2:
            raise RuntimeError("stalled prefill")
    wall = (time.perf_counter_ns() - t) / 1e6
    delta = [
        b - a for a, b in zip(before, engine.metal_command_times(False), strict=True)
    ]
    if delta[2] or not delta[0] or not delta[1]:
        raise RuntimeError("missing GPU timestamps")
    for _ in range(3):
        if events[-1].finish:
            break
        (event,) = engine.tick(watch=WATCH)
        events.append(event)
    if len(events) != 4 or any(
        e.id != job
        or e.prompt_tokens != prefix + tail
        or e.cached_tokens != prefix
        or len(e.logits) != 32
        for e in events
    ):
        raise RuntimeError("unexpected generation or cache accounting")
    stats = engine.stats()
    if (
        stats["reserved"] != prefix
        or stats["resident"] != prefix
        or stats["queued"]
        or stats["active"]
    ):
        raise RuntimeError("private state retained")
    tokens = [e.token for e in events]
    scores = json.dumps([(e.token, e.logits) for e in events], allow_nan=False).encode()
    rss = (
        int(
            subprocess.check_output(
                ["ps", "-p", str(os.getpid()), "-o", "rss="], timeout=5
            )
        )
        / 1024
    )
    return {
        "rss_mib": rss,
        "wall_ms": wall,
        "gpu_ms": delta[1] / 1e6,
        "commands": delta[0],
        "ticks": ticks,
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "tokens": tokens,
        "digest": hashlib.sha256(scores).hexdigest(),
    }


def worker(pages, prefix, fmt, repeats):
    with Engine(
        MODEL,
        backend="metal",
        slots=8192,
        concurrency=4,
        kv_format=fmt,
        public_prefix=" hello" * prefix,
        metal_prefill_pages=pages,
    ) as engine:
        for n in (1024, 4096):
            trial(engine, prefix, n)
            for _ in range(repeats):
                print(
                    json.dumps(
                        dict(
                            prefix=prefix,
                            tail=n,
                            fmt=fmt,
                            pages=pages,
                            **trial(engine, prefix, n),
                        )
                    ),
                    flush=True,
                )


def run(args):
    if sha(MODEL) != PIN:
        raise ValueError("unexpected original model")
    args.output.mkdir()
    configs = [
        (Path(lib).resolve(), int(pages))
        for lib, pages in (s.rsplit(",", 1) for s in args.config)
    ]
    identities = {str(path): sha(path) for path, _ in configs}
    (args.output / "libraries.json").write_text(json.dumps(identities, indent=2))
    rows = []
    for fmt in args.formats:
        for prefix in (0, 1024):
            for order in range(args.passes):
                for lib, pages in configs if order % 2 == 0 else reversed(configs):
                    env = {
                        k: v
                        for k, v in os.environ.items()
                        if not k.startswith("SLIE_METAL_")
                    }
                    if args.tensor:
                        env.update(
                            SLIE_METAL_COMPUTE="fp16",
                            SLIE_METAL_FLASH="1",
                            SLIE_METAL_TENSOR="1",
                            SLIE_METAL_MATMUL="1",
                        )
                    env["SLIE_LIBRARY"] = str(lib)
                    cmd = [
                        sys.executable,
                        __file__,
                        "--worker",
                        str(pages),
                        str(prefix),
                        fmt,
                        str(args.repeats),
                    ]
                    raw = subprocess.check_output(cmd, env=env, text=True, timeout=180)
                    batch = [
                        dict(
                            lib=str(lib),
                            order=order,
                            tensor=args.tensor,
                            **json.loads(line),
                        )
                        for line in raw.splitlines()
                    ]
                    with (args.output / "measurements.jsonl").open("a") as stream:
                        for row in batch:
                            stream.write(json.dumps(row) + "\n")
                    rows.extend(batch)
                    print(
                        fmt,
                        prefix,
                        order,
                        lib.name,
                        pages,
                        round(batch[-1]["wall_ms"], 1),
                        flush=True,
                    )
    summary = []
    for fmt in args.formats:
        for prefix in (0, 1024):
            for n in (1024, 4096):
                cases = [
                    r
                    for r in rows
                    if (r["fmt"], r["prefix"], r["tail"]) == (fmt, prefix, n)
                ]
                if len({r["digest"] for r in cases}) != 1:
                    raise RuntimeError(f"watched scores changed: {fmt} {prefix} {n}")
                for lib, pages in configs:
                    batch = [
                        r for r in cases if r["pages"] == pages and r["lib"] == str(lib)
                    ]
                    if len(batch) != args.passes * args.repeats:
                        raise RuntimeError("incomplete trial")
                    values = {
                        key: statistics.median(r[key] for r in batch)
                        for key in (
                            "wall_ms",
                            "gpu_ms",
                            "commands",
                            "ticks",
                            "peak_mib",
                            "rss_mib",
                        )
                    }
                    summary.append(
                        dict(
                            tensor=args.tensor,
                            fmt=fmt,
                            prefix=prefix,
                            tail=n,
                            lib=lib.name,
                            pages=pages,
                            **values,
                        )
                    )
    if sha(MODEL) != PIN or any(
        sha(Path(path)) != digest for path, digest in identities.items()
    ):
        raise RuntimeError("measurement artifact changed")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _, _, pages, prefix, fmt, repeats = sys.argv
        worker(int(pages), int(prefix), fmt, int(repeats))
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("output", type=Path)
        parser.add_argument("config", nargs="+")
        parser.add_argument("--formats", nargs="+", default=["fp32", "int4"])
        parser.add_argument("--repeats", type=int, default=3)
        parser.add_argument("--tensor", action="store_true")
        parser.add_argument("--passes", type=int, default=2)
        run(parser.parse_args())
