"""Time a shared Metal step with ongoing streams, one full page and one final prompt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine


def sample(engine, streams, length):
    # Fixed single-token operands and public page on the pinned Qwen tokenizer.
    before = engine.stats()
    jobs = [engine.submit(" hello"*64+" test"*(i+1), 3) for i in range(streams)]
    history = [engine.tick()]
    if [e.id for e in history[0]] != jobs:
        raise ValueError("missing initial stream")
    jobs += [engine.submit(" hello"*64+" today"*97, 2),
             engine.submit(" hello"*64+" test"*length, 1)]
    pre = engine.stats()
    counters = engine.metal_profile(True)
    start = time.perf_counter_ns()
    history.append(engine.tick())
    elapsed = time.perf_counter_ns()-start
    commands, gpu, missing = (b-a for a,b in zip(counters,engine.metal_profile(False)))
    after = engine.stats()
    if (after["processed"]-pre["processed"] != streams+length+64 or
            after["pending_prefill"] != 33 or missing or not gpu or
            [e.id for e in history[-1]] != jobs[:-2]+jobs[-1:]):
        raise ValueError("incorrect mixed step")
    history.extend([engine.tick(), engine.tick()])
    if ([e.id for e in history[2]] != jobs[:-1] or [e.id for e in history[3]] != jobs[-2:-1]
            or any(not e.finish for e in history[2][:-1]+history[3])):
        raise ValueError("incorrect continuation")
    final = engine.stats()
    if (final["active"] or final["queued"] or final["reserved"]!=64 or final["resident"]!=64
            or final["hits"]-before["hits"] != len(jobs)*64):
        raise ValueError("incorrect cache accounting")
    trace = [[(jobs.index(e.id), e.token, e.finish) for e in step] for step in history]
    digest = hashlib.sha256(json.dumps(trace).encode()).hexdigest()
    return dict(length=length, ms=elapsed/1e6, gpu_ms=gpu/1e6, commands=commands, digest=digest)


def trial(args):
    with Engine(args.model,backend="metal",kv_format="bf16",public_prefix=" hello"*64,
                slots=64+192*(args.streams+2),concurrency=args.streams+2,
                metal_join_pages=args.enable_join) as engine:
        sample(engine,args.streams,32)
        return [sample(engine,args.streams,n) for n in args.lengths]


def compare(rows, lengths, pairs):
    baseline = {}
    for i,row in enumerate(rows):
        arm = ("original","joined","joined","original")[i%4]
        if row["arm"]!=arm or [r["length"] for r in row["samples"]]!=lengths:
            raise ValueError("unexpected trial order")
        for r in row["samples"]:
            if (r["commands"]!=(3 if arm=="original" else 2) or
                    baseline.setdefault(r["length"],r["digest"])!=r["digest"] or
                    not 0<r["ms"]<float("inf") or not 0<r["gpu_ms"]<float("inf")):
                raise ValueError("changed generation, work or timing")
    if len(rows)!=2*pairs:
        raise ValueError("missing trial")
    return {arm:{k:statistics.median(sum(r[k] for r in row["samples"])
                                    for row in rows if row["arm"]==arm)
                 for k in ("ms","gpu_ms","commands")} for arm in ("original","joined")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("joined",type=Path)
    p.add_argument("--streams",type=int,default=14)
    p.add_argument("--lengths",type=int,nargs="+",default=[20,24,28,32,33,40,48,64])
    p.add_argument("--pairs",type=int,default=3)
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--enable-join",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    if not (2<=a.streams<=62 and all(20<=n<=64 for n in a.lengths) and a.pairs>=1):
        p.error("expected 2..62 streams, 20..64 final prompt positions and positive pairs")
    if a.worker:
        print(json.dumps(trial(a)))
    else:
        rows=[]
        for i in range(a.pairs):
            for arm in (("original","joined") if i%2==0 else ("joined","original")):
                env=dict(os.environ,SLIE_LIBRARY=str(getattr(a,arm).resolve()))
                cmd=[sys.executable,*sys.argv,"--worker"]
                if arm=="joined" and a.original.resolve()==a.joined.resolve():
                    cmd.append("--enable-join")
                samples=json.loads(subprocess.check_output(cmd,env=env))
                rows.append(dict(arm=arm,samples=samples))
                print(json.dumps(rows[-1]),flush=True)
        print(json.dumps(compare(rows,a.lengths,a.pairs)))
