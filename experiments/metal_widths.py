"""Alternate Metal builds on fixed-width decoding after identical prefill."""
import argparse
import hashlib
import json
import math
import re
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine


def measure(engine,width,steps):
    prefix = " hello"*64
    jobs = {engine.submit(prefix+f" {i}\ndef square_{i}(x):\n    return",steps+1):i for i in range(width)}
    initial = engine.tick()
    if len(initial)!=width or any(e.cached_tokens!=64 or e.finish for e in initial):
        raise RuntimeError("seed changed or did not fit one tick")
    history = [initial]
    before = engine.metal_profile(True)
    start = time.perf_counter_ns()
    for _ in range(steps):
        history.append(engine.tick())
    elapsed = time.perf_counter_ns()-start
    after = engine.metal_profile(False)
    for step,events in enumerate(history):
        if ([jobs[e.id] for e in events]!=list(range(width))
                or any(e.generated!=step+1 or bool(e.finish)!=(step==steps) for e in events)):
            raise RuntimeError(f"width {width} changed at step {step}")
    stats = engine.stats()
    if stats["active"] or stats["queued"] or stats["reserved"]!=64 or stats["resident"]!=64:
        raise RuntimeError("failed to drain")
    trace = [(jobs[e.id],e.token,e.finish) for events in history for e in events]
    commands,ns,missing = (y-x for x,y in zip(before,after))
    if commands!=steps or missing:
        raise RuntimeError("incomplete timing or unexpected dispatch count")
    return dict(width=width,steps=steps,ms=elapsed/1e6/steps,gpu_ms=ns/1e6/steps,
                tps=width*steps*1e9/elapsed,
                digest=hashlib.sha256(json.dumps(trace).encode()).hexdigest())


def compare(rows):
    traces = {}
    groups = {}
    for row in rows:
        width = row["width"]
        if traces.setdefault(width,row["digest"])!=row["digest"]:
            raise ValueError(f"generation changed at width {width}")
        groups.setdefault((row["library"],width),[]).append(row)
    return [dict(library=lib,width=w,samples=len(batch),
                 **{k:statistics.median(r[k] for r in batch) for k in ("ms","gpu_ms","tps")})
            for (lib,w),batch in sorted(groups.items())]


def audit(records,libraries,widths,steps,pairs):
    """Check the trial grid, order, throughput arithmetic and cross-build digests."""
    expected=[]
    for i in range(pairs):
        for lib in (libraries if i%2==0 else libraries[::-1]):
            for w in (widths if i%2==0 else widths[::-1]):
                expected.append((str(lib),w,i+1))
    rows=records[:-1]
    if not expected or [(r["library"],r["width"],r["trial"]) for r in rows]!=expected:
        raise ValueError("incomplete or reordered trials")
    for row in rows:
        if (row["steps"]!=steps or not re.fullmatch("[a-f0-9]{64}",row["digest"])
                or any(not 0 < row[k] < math.inf for k in ("ms","tps","gpu_ms"))
                or not math.isclose(row["ms"]*row["tps"],row["width"]*1000,rel_tol=1e-10)):
            raise ValueError("invalid fixed-width measurement")
    result=compare(rows)
    if records[-1]!={"medians":result}:
        raise ValueError("incorrect medians")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--widths",type=int,nargs="+",required=True)
    p.add_argument("--steps",type=int,default=12)
    p.add_argument("--pairs",type=int,default=2)
    p.add_argument("--model",default="models/qwen.gguf")
    p.add_argument("--library",type=Path,action="append")
    p.add_argument("--audit",type=Path,help="verify a saved JSONL run against the specified grid")
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    if (a.pairs<1 or not 1<=a.steps<=63 or len(set(a.widths))!=len(a.widths)
            or any(not 1<=w<=64 for w in a.widths)):
        p.error("use distinct widths in 1..64, steps in 1..63 and positive pair count")
    if a.worker:
        with Engine(a.model,backend="metal",kv_format="bf16",public_prefix=" hello"*64,
                    concurrency=max(a.widths),slots=64+128*max(a.widths)) as engine:
            for width in a.widths:
                warmup=measure(engine,width,a.steps)
                row=measure(engine,width,a.steps)
                if row["digest"]!=warmup["digest"]:
                    raise ValueError("warmup mismatch")
                print(json.dumps(row),flush=True)
    else:
        libs=a.library or [Path("build/libslie_engine.dylib")]
        if len(set(l.resolve() for l in libs))!=len(libs):
            p.error("duplicate library")
        if a.audit:
            records=[json.loads(line) for line in a.audit.read_text().splitlines()]
            print(json.dumps(audit(records,libs,a.widths,a.steps,a.pairs),indent=2))
            sys.exit(0)
        rows=[]
        for i in range(a.pairs):
            widths=a.widths if i%2==0 else a.widths[::-1]
            for lib in (libs if i%2==0 else libs[::-1]):
                out=subprocess.check_output([sys.executable,__file__,"--worker","--model",a.model,
                     "--steps",str(a.steps),"--widths",*map(str,widths)],
                     env={**os.environ,"SLIE_LIBRARY":str(lib.resolve())})
                batch=[dict(json.loads(line),library=str(lib),trial=i+1) for line in out.splitlines()]
                if [r["width"] for r in batch]!=widths:
                    raise RuntimeError("missing batch widths")
                rows.extend(batch)
                compare(rows)
                for row in batch:
                    print(json.dumps(row),flush=True)
        summary=dict(medians=compare(rows))
        audit([*rows,summary],libs,a.widths,a.steps,a.pairs)
        print(json.dumps(summary))
