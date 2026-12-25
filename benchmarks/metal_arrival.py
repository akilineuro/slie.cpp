"""Measure a submit or cancellation blocked inside an in-flight paged Metal tick."""

import argparse
import itertools
import json
import math
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from .paged_metal import MODEL, PIN, WATCH
else:
    from paged_metal import MODEL, PIN, WATCH

from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha

CONFIGS = ((1, 0, 0), (4, 0, 0), (8, 0, 0), (8, 128, 0), (8, 128, 32))
PREFIX = " hello" * 128
LONG = PREFIX + " test" * 1536
SHORT = PREFIX + " today" * 16
CLOCK = time.perf_counter_ns


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def drained(engine):
    s = engine.stats()
    require(
        s["reserved"] == s["resident"] == 128
        and not any(s[k] for k in ("active", "queued", "pending_prefill")),
        "undrained pool",
    )
    return s


def reference(engine, prompt, count):
    job = engine.submit(prompt, count)
    events = []
    for _ in range(64):
        events.extend(engine.tick(watch=WATCH))
        if events and events[-1].finish:
            break
    require(
        len(events) == count
        and all(e.id == job and e.cached_tokens == 128 for e in events),
        "bad reference",
    )
    drained(engine)
    return events


def check(events, ref):
    require(len(events) == len(ref), "missing outputs")
    worst = 0
    for e, r in zip(events, ref, strict=True):
        require(
            (e.token, e.piece, e.prompt_tokens, e.generated, e.finish, e.cached_tokens)
            == (
                r.token,
                r.piece,
                r.prompt_tokens,
                r.generated,
                r.finish,
                r.cached_tokens,
            ),
            "changed generation",
        )
        require(len(e.logits) == len(r.logits) == len(WATCH), "missing scores")
        for a, b in zip(e.logits, r.logits, strict=True):
            require(math.isfinite(a) and math.isfinite(b), "invalid scores")
            worst = max(worst, abs(a - b))
    return worst


def overlap(engine, pool, action):
    # The native function releases the GIL. Timestamp its return under the
    # same lock and reject a run if the competing caller missed that window.
    future = pool.submit(engine.tick, watch=WATCH)
    deadline = CLOCK() + 2_000_000_000
    while not engine._lock.locked():
        if future.done() or CLOCK() > deadline:
            future.result()
            raise RuntimeError("missed tick start")
        time.sleep(0.00005)
    time.sleep(0.001)
    arrival = CLOCK()
    result = action()
    done = CLOCK()
    require(not future.result(), "unexpected first token in intermediate tick")
    require(arrival < engine._tick_return_time <= done, "missed in-flight tick")
    return result, arrival, (done - arrival) / 1e6


def trial(engine, pool, config, refs):
    pages, budget, decode = config
    engine.set_metal_prefill_pages(pages)
    engine.set_prefill_budget(budget)
    engine.set_decode_prefill_budget(decode)

    def begin():
        before = drained(engine)
        start = CLOCK()
        job = engine.submit(LONG, 4)
        for _ in range(512 // min(pages * 64, budget or 512)):
            require(not engine.tick(), "early event")
        s = engine.stats()
        require(
            s["pending_prefill"] == 1024
            and s["processed"] - before["processed"] == 512,
            "unequal starting point",
        )
        return job, start, s

    long_id, _, before = begin()
    ok, _, cancel_ms = overlap(engine, pool, lambda: engine.cancel(long_id))
    after = drained(engine)
    chunk = after["processed"] - before["processed"]
    require(
        ok
        and after["cancelled_prefill"] == before["cancelled_prefill"] + 1
        and chunk == min(pages * 64, budget or 512),
        "wrong cancellation or chunk",
    )
    long_id, start, before = begin()
    short_id, arrival, submit_ms = overlap(
        engine, pool, lambda: engine.submit(SHORT, 8)
    )
    require(
        engine.stats()["processed"] - before["processed"] == chunk,
        "unequal admission tick",
    )
    times = {long_id: [], short_id: []}
    events = {k: [] for k in times}
    for _ in range(48):
        batch = engine.tick(watch=WATCH)
        now = CLOCK()
        for e in batch:
            events[e.id].append(e)
            times[e.id].append(now)
        if all(seq and seq[-1].finish for seq in events.values()):
            break
    long_error = check(events[long_id], refs[0])
    short_error = check(events[short_id], refs[1])
    drained(engine)
    short = times[short_id]
    gaps = [(b - a) / 1e6 for a, b in itertools.pairwise(short)]
    return {
        "config": config,
        "chunk": chunk,
        "submit_ms": submit_ms,
        "cancel_ms": cancel_ms,
        "short_first_ms": (short[0] - arrival) / 1e6,
        "long_first_ms": (times[long_id][0] - start) / 1e6,
        "short_end_ms": (short[-1] - arrival) / 1e6,
        "median_gap_ms": statistics.median(gaps),
        "worst_gap_ms": max(gaps),
        "max_score_delta": max(long_error, short_error),
        "long_score_delta": long_error,
        "short_score_delta": short_error,
    }


def run(dest, repeats):
    require(
        sha(MODEL) == PIN and repeats >= 2 and repeats % 2 == 0, "model or repeat count"
    )
    lib = Path(os.environ["SLIE_LIBRARY"])
    identity = sha(lib)
    dest.mkdir(parents=True)
    with (
        Engine(
            MODEL,
            backend="metal",
            concurrency=4,
            slots=4096,
            kv_format="fp32",
            public_prefix=PREFIX,
        ) as engine,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        engine._tick_return_clock = CLOCK
        profile = engine.metal_dispatch_profile(True)
        refs = (reference(engine, LONG, 4), reference(engine, SHORT, 8))
        dispatch = engine.metal_dispatch_profile(False)
        require(
            dispatch["tensor_linear"] > profile["tensor_linear"],
            "expected tensor dispatch",
        )
        rows = []
        with (dest / "samples.jsonl").open("x") as stream:
            for turn in range(-1, repeats):
                for config in CONFIGS if turn % 2 == 0 else reversed(CONFIGS):
                    row = trial(engine, pool, config, refs)
                    if turn >= 0:
                        rows.append(row)
                        print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                print("pass", turn, flush=True)
    require(sha(MODEL) == PIN and sha(lib) == identity, "artifact drift")
    report = {
        "model": PIN,
        "library": identity,
        "odd_head": os.environ.get("SLIE_METAL_ODD_HEAD") == "1",
        "repeats": repeats,
        "reference_tensor_linear_dispatches": dispatch["tensor_linear"]
        - profile["tensor_linear"],
        "tokens": [[e.token for e in r] for r in refs],
        "summary": [],
    }
    for config in CONFIGS:
        samples = [r for r in rows if r["config"] == config]
        result = {
            "config": config,
            "chunk": samples[0]["chunk"],
            "max_score_delta": max(r["max_score_delta"] for r in samples),
        }
        for key in samples[0]:
            if key.endswith("_ms"):
                values = sorted(r[key] for r in samples)
                result[key] = [
                    statistics.median(values),
                    values[math.ceil(0.95 * len(values)) - 1],
                ]
        report["summary"].append(result)
    (dest / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--odd-head", action="store_true")
    args = parser.parse_args()
    for key in list(os.environ):
        if key.startswith("SLIE_METAL_"):
            del os.environ[key]
    os.environ.update(
        SLIE_METAL_COMPUTE="fp16",
        SLIE_METAL_FLASH="1",
        SLIE_METAL_TENSOR="1",
        SLIE_METAL_MATMUL="1",
    )
    if args.odd_head:
        os.environ["SLIE_METAL_ODD_HEAD"] = "1"
    run(args.output, args.repeats)
