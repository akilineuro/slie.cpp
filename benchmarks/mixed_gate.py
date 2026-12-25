"""Compare 64 and 128 row Metal gates during mixed-length arrivals on pinned Qwen."""

import hashlib
import json
import os
import re
import resource
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha

from benchmarks.metal_arrival import CLOCK, PREFIX, SHORT, overlap, require
from benchmarks.paged_gate import gate_environment
from benchmarks.paged_metal import MODEL, PIN, WATCH

PROMPTS = (PREFIX + " test" * 512, PREFIX + " blue" * 768, SHORT)
LENGTHS = (640, 896, 144)
STEPS = (4, 4, 8)
METRICS = (
    "first_ms",
    "long_ms",
    "short_ms",
    "gap_ms",
    "max_gap_ms",
    "cancel_ms",
    "gpu_ms",
)


def drained(engine, cached):
    state = engine.stats()
    require(
        state["resident"] == state["reserved"] == cached
        and not any(state[k] for k in ("active", "queued", "pending_prefill")),
        "cache leak",
    )
    return state


def trial(engine, pool, cached, wide):
    before = drained(engine, cached)
    pair = [engine.submit(p, 4) for p in PROMPTS[:2]]
    require(not engine.tick(), "early cancellation probe")
    ok, _, delay = overlap(engine, pool, lambda: engine.cancel(pair[0]))
    require(ok and engine.cancel(pair[1]), "cancel failed")
    base = drained(engine, cached)
    require(
        base["cancelled_prefill"] == before["cancelled_prefill"] + 2
        and base["processed"] - before["processed"] == 256,
        "unequal cancellation probe",
    )
    start_profile = engine.metal_dispatch_profile(True, gate_width=True)
    start = CLOCK()
    jobs = [engine.submit(p, 4) for p in PROMPTS[:2]]
    require(not engine.tick(), "early output")
    short, arrival, _ = overlap(engine, pool, lambda: engine.submit(SHORT, 8))
    jobs.append(short)
    times = {k: [] for k in jobs}
    outputs = {k: [] for k in jobs}
    for _ in range(48):
        events = engine.tick(watch=WATCH)
        now = CLOCK()
        for e in events:
            i = jobs.index(e.id)
            times[e.id].append(now)
            require(
                e.cached_tokens == cached
                and e.prompt_tokens == LENGTHS[i]
                and e.generated == len(times[e.id])
                and len(e.logits) == len(WATCH)
                and e.finish == ("length" if e.generated == STEPS[i] else None),
                "stream mismatch",
            )
            outputs[e.id].append([e.token, e.piece.hex(), e.logits])
        if tuple(map(len, times.values())) == STEPS:
            break
    else:
        raise AssertionError("incomplete decode")
    end = engine.metal_dispatch_profile(False, gate_width=True)
    delta = {k: v - start_profile[k] for k, v in end.items()}
    require(
        delta["tensor_swiglu"] > 0
        and (delta["tensor_swiglu128"] > 0) == bool(wide)
        and not delta["missing"]
        and delta["gpu_ns"] > 0,
        str(delta),
    )
    stats = drained(engine, cached)
    require(stats["hits"] - base["hits"] == 3 * cached, "incorrect prefix reuse")
    gaps = [(b - a) / 1e6 for a, b in zip(times[short], times[short][1:])]
    return {
        "cached": cached,
        "first_ms": (times[jobs[0]][0] - start) / 1e6,
        "long_ms": (times[jobs[1]][0] - start) / 1e6,
        "short_ms": (times[short][0] - arrival) / 1e6,
        "gap_ms": statistics.median(gaps),
        "max_gap_ms": max(gaps),
        "cancel_ms": delay,
        "gpu_ms": delta["gpu_ns"] / 1e6,
        "gates": delta["tensor_swiglu"],
        "wide": delta["tensor_swiglu128"],
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "digest": hashlib.sha256(
            json.dumps(list(outputs.values()), allow_nan=False).encode()
        ).hexdigest(),
    }


def worker(wide):
    for cached in (0, 128):
        with (
            Engine(
                MODEL,
                backend="metal",
                slots=4096,
                concurrency=4,
                kv_format="fp32",
                public_prefix=PREFIX if cached else "",
                metal_prefill_pages=1,
            ) as engine,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            engine._tick_return_clock = CLOCK
            trial(engine, pool, cached, wide)
            for _ in range(3):
                print(json.dumps(trial(engine, pool, cached, wide)), flush=True)


def summarize(rows):
    require(
        len(rows) == 24 and len({s["digest"] for s in rows}) == 1,
        "missing trial or score drift",
    )
    summary = []
    for cached in (0, 128):
        subset = [s for s in rows if s["cached"] == cached]
        require(len({s["gates"] for s in subset}) == 1, "schedule drift")
        for gate in (64, 128):
            group = [s for s in subset if s["gate"] == gate]
            require(
                len(group) == 6 and len({s["wide"] for s in group}) == 1, "gate drift"
            )
            summary.append(
                {
                    "cached": cached,
                    "gate": gate,
                    "gates": group[0]["gates"],
                    "wide": group[0]["wide"],
                    "peak_mib": max(s["peak_mib"] for s in group),
                    **{k: statistics.median(s[k] for s in group) for k in METRICS},
                }
            )
    return summary


def run(root):
    library = Path(os.environ["SLIE_LIBRARY"]).resolve()
    original = sha(library)
    require(sha(MODEL) == PIN, "wrong model")
    root.mkdir()
    rows = []
    scratch = None
    for i, wide in enumerate((0, 1, 1, 0)):
        base = root / f"pass-{i}"
        with (
            base.with_suffix(".jsonl").open("x") as out,
            base.with_suffix(".log").open("x") as log,
        ):
            subprocess.run(
                [sys.executable, "-m", "benchmarks.mixed_gate", "--worker", str(wide)],
                env=gate_environment(library, wide),
                stdout=out,
                stderr=log,
                timeout=180,
                check=True,
            )
        data = base.with_suffix(".log").read_text()
        sizes = sorted(map(int, re.findall(r"SLIE memory scratch payload=(\d+)", data)))
        require(
            data.count("SLIE memory mapped ") == 2
            and sizes
            and (scratch is None or sizes == scratch),
            "mapping or scratch changed",
        )
        scratch = sizes
        samples = list(
            map(json.loads, base.with_suffix(".jsonl").read_text().splitlines())
        )
        require(
            [s["cached"] for s in samples] == [0] * 3 + [128] * 3, "missing samples"
        )
        rows.extend({**s, "gate": 128 if wide else 64} for s in samples)
        print("pass", i, flush=True)
    require(original == sha(library) and sha(MODEL) == PIN, "input changed")
    report = {
        "library": original,
        "model": PIN,
        "scratch_allocations": len(scratch),
        "largest_scratch_bytes": max(scratch),
        "summary": summarize(rows),
    }
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(int(sys.argv[2]))
    else:
        run(Path(sys.argv[1]))
