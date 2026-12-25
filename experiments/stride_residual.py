"""Recheck targets on the actual parent and overlap a necessary fit with bursts."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns as now

import stride_fit as f
import audit_stride as audit
from stride_transfer import main, r, h, check, decode, vocabulary, run
from slie_cpp import slice_residual

OLD = Path("runs/stride-fit-01")
WIDTH = (4,16)


def select(groups,seed):
    rows = r.read(OLD/f"{seed}-1-trace.json")[:15]
    tasks = groups["first"]+groups["second"]+groups["protected"]
    targets = r.read(OLD/"plan.json")["targets"]
    pieces = vocabulary(r.BUILD/"slie",r.MODEL,{t for row in rows for t,_,_ in row})
    train,keep = {},{}
    for (name,left,right,p),row in zip(tasks,rows,strict=True):
        _,_,a,b = next(t for t in h.OPERATIONS if t[0]==name)
        raw = decode(row,pieces)
        decision = slice_residual.classify(left,right,raw,targets.get(p,"").encode(),
               lambda n,k:tuple(a(list(range(n)),k)),lambda n,k:tuple(b(n,k)))
        if decision=="keep":
            keep[p] = [t for t,_,_ in row]
        elif decision=="train":
            train[p] = targets[p]
        else:
            raise ValueError("unverified example")
    if train:
        body,counts = h.r.payload(r.BUILD/"slie",r.MODEL,train,keep)
    else:
        body,counts = b"",None
    return dict(train=list(train),keep=list(keep),counts=counts,
                digest=hashlib.sha256(body).hexdigest()),body


def setup():
    with redirect_stdout(sys.stderr):
        groups = main(OLD,False)
    plans,bodies = {},{}
    for seed in h.SEEDS:
        plans[str(seed)],bodies[seed] = select(groups,seed)
    paths = [__file__,slice_residual.__file__,audit.__file__,OLD/"transfer.json",
             OLD/"base-trace.json",*(OLD/f"{s}-{i}-trace.json" for s in h.SEEDS for i in (1,2))]
    return dict(plans=plans,inputs={str(p):r.t.digest(p) for p in paths}),bodies,groups


def train(out,seed,body):
    start = now()
    result = subprocess.check_output([f.FIT,r.MODEL,out/f"{seed}.slie","--seed",str(seed),
            *h.r.FLAGS,"--parent",OLD/f"{seed}-1.slie"],input=body,timeout=600)
    return dict(start=start,end=now(),info=dict(line.split("\t") for line in result.decode().splitlines()))


def save(out,name,data):
    with (out/f"{name}.json").open("x") as stream:
        json.dump(data,stream)


def collect(out):
    check(os.environ.get("SLIE_THREADS")=="4","threads")
    plan,bodies,groups = setup()
    out.mkdir(mode=0o700,exist_ok=False)
    save(out,"plan",plan)
    prompts = [q for bank in groups.values() for *_,q in bank]
    with r.c.Engine(r.MODEL,backend="metal",slots=2048,concurrency=16) as engine:
        check(Path(engine._lib._name).samefile(r.BUILD/"libslie_engine.dylib"),"library")
        for seed,body in bodies.items():
            if not body:
                print(seed,"skipped",flush=True)
                continue
            rows = []
            def burst():
                width = WIDTH[len(rows)%2]
                start = now()
                traces = run.collect(engine,0,prompts[:width])
                rows.append(dict(start=start,end=now(),traces=traces))
            for _ in range(8):
                burst()
            with ThreadPoolExecutor(max_workers=1) as pool:
                job = pool.submit(train,out,seed,body)
                while not job.done() and len(rows)<160:
                    burst()
                result = job.result()
            save(out,f"{seed}-fit",result)
            save(out,f"{seed}-bursts",rows)
            info = result["info"]
            parent = r.read(OLD/f"{seed}-1.json")["info"]["adapter_id"]
            path = out/f"{seed}.slie"
            f.validate(path,seed,body,plan["plans"][str(seed)]["counts"],info,parent,r.t.digest(r.MODEL),2)
            version = engine._stage(path,info["adapter_id"],parent,final_down=True)
            try:
                save(out,f"{seed}-trial",run.collect(engine,version,prompts))
            finally:
                check(engine._retire(version),"retire")
            save(out,f"{seed}-restored",run.collect(engine,0,prompts))
            print(seed,len(rows),"bursts",flush=True)


if __name__=="__main__":
    collect(Path(sys.argv[1]))
