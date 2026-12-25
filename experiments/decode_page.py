"""Compare separate and combined Metal commands for a full page and 1-3 decoders."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
import time
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine

PREFIX=" hello"*64


def sample(engine,width,watch=()):
    start=engine.stats()
    ids=[engine.submit(PREFIX+" blue"*(i+3),4) for i in range(width)]
    first=engine.tick(watch=watch)
    if [e.id for e in first]!=ids or any(e.finish for e in first):
        raise ValueError("missing streams")
    ids.append(engine.submit(PREFIX+" today"*97,2))
    before=engine.stats()
    counts=engine.metal_profile(True)
    begin=time.perf_counter_ns()
    second=engine.tick(watch=watch)
    elapsed=time.perf_counter_ns()-begin
    commands,gpu,missing=(a-b for a,b in zip(engine.metal_profile(False),counts))
    if (missing or gpu<=0 or [e.id for e in second]!=ids[:-1]
            or engine.stats()["processed"]-before["processed"]!=width+64
            or engine.prompt_progress()!={ids[-1]:64}):
        raise ValueError("invalid mixed tick")
    events=[first,second,engine.tick(watch=watch),engine.tick(watch=watch)]
    if [e.id for e in events[2]]!=ids or [e.id for e in events[3]]!=ids:
        raise ValueError("missing continuation")
    final=engine.stats()
    if (final["resident"]!=64 or final["reserved"]!=64 or final["hits"]-start["hits"]!=len(ids)*64
            or final["active"] or final["queued"] or any(not e.finish for e in events[-1])):
        raise ValueError("incomplete drain")
    trace=[[(ids.index(e.id),e.token,e.piece.hex(),e.finish,e.logits) for e in row] for row in events]
    digest=hashlib.sha256(json.dumps(trace,allow_nan=False).encode()).hexdigest()
    return dict(width=width,commands=commands,host_ms=elapsed/1e6,gpu_sum_ms=gpu/1e6,digest=digest)


def summarize(records):
    results={}
    for width in (1,2,3):
        runs=[r for r in records if r["width"]==width]
        if (not runs or len(runs)%4 or len({r["digest"] for r in runs})!=1
                or any(r["commands"]!=(2,1,1,2)[i%4] or r["joined"]!=(i%4 in (1,2))
                       for i,r in enumerate(runs))):
            raise ValueError("unmatched commands or token results")
        results[width]={}
        for mode in (False,True):
            results[width]["joined" if mode else "separate"]={
                k:median(r[k] for r in runs if r["joined"]==mode) for k in ("host_ms","gpu_sum_ms")}
        results[width]["pairs_won"]=sum((a["host_ms"]<b["host_ms"] if a["joined"]
                                        else b["host_ms"]<a["host_ms"]) for a,b in zip(runs[::2],runs[1::2]))
    return results


def run(args):
    if args.blocks<1:
        raise ValueError("need positive block count")
    records=[]
    with ExitStack() as stack:
        engines=[]
        for path in (args.original,args.candidate):
            with patch.dict(os.environ,SLIE_LIBRARY=str(path.resolve())):
                engines.append(stack.enter_context(Engine(args.model,backend="metal",kv_format="bf16",
                                                          concurrency=4,slots=1024,public_prefix=PREFIX)))
        for width in (1,2,3):
            if len({sample(e,width,[7,481,6306])["digest"] for e in engines})!=1:
                raise ValueError("changed scores or continuation")
        for _ in range(args.blocks):
            for mode in (False,True,True,False):
                for width in (1,2,3):
                    records.append(dict(joined=mode,**sample(engines[mode],width)))
    def digest(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()
    return dict(model=digest(args.model),original=digest(args.original),candidate=digest(args.candidate),
                samples=records,report=summarize(records))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","original","candidate"):
        p.add_argument(key,type=Path)
    p.add_argument("--blocks",type=int,default=3)
    print(json.dumps(run(p.parse_args()),indent=2))
