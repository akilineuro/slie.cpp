"""Measure local Metal shared-prefix service during real, isolated CPU fits."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_divergence as trial
from experiments.down_divergence import q
from experiments.collect_divergence import reconstruct
from experiments.audit_down_qualification import audit_divergence
from experiments.token_traces import audit_answers

CLIENTS = 24
PREFIX = " hello"*64
PROMPTS = [PREFIX+f" {i}" for i in range(CLIENTS)]


def wave(d,start_fit=None):
    start = time.monotonic()
    keys = [d.submit(text,8) for text in PROMPTS]
    rows = {k:[] for k in keys}
    first,finish = {},{}
    for tick in range(32):
        events = d.tick()
        now = time.monotonic()
        for event in events:
            key = event.id
            if key in finish or key not in rows:
                raise RuntimeError("misrouted response")
            first.setdefault(key,now-start)
            rows[key].append((event.token,event.piece,event.finish))
            if event.finish:
                finish[key] = now-start
        if tick==0 and start_fit:
            if d.stats()["active"]!=CLIENTS:
                raise RuntimeError("fit did not start with all slots occupied")
            start_fit()
        if len(finish)==CLIENTS:
            break
    stats = d.stats()
    if (len(finish)!=CLIENTS or len(rows)!=CLIENTS or stats["active"] or stats["queued"]
            or stats["reserved"]!=64 or stats["resident"]!=64 or stats["version"]!=q.BASE
            or stats["canary"] or any(not 1<=len(row)<=8 for row in rows.values())):
        raise RuntimeError("invalid drain, cache or base version")
    return [rows[k] for k in keys],dict(first=list(first.values()),finish=list(finish.values()),
                                       elapsed=time.monotonic()-start)


def summary(samples):
    if not samples:
        raise ValueError("no complete waves")
    for row in samples:
        if (len(row["first"])!=CLIENTS or len(row["finish"])!=CLIENTS
                or not math.isfinite(row["elapsed"])
                or any(not 0<a<=b<=row["elapsed"] for a,b in zip(row["first"],row["finish"]))):
            raise ValueError("invalid wave measurements")
    def p95(key):
        times = sorted(v for row in samples for v in row[key])
        return times[math.ceil(.95*len(times))-1]*1000
    count = len(samples)*CLIENTS
    return dict(requests=count,first_p95_ms=p95("first"),finish_p95_ms=p95("finish"),
                requests_s=count/sum(row["elapsed"] for row in samples))


def run(build,model,directory,budgets):
    if not budgets or any(n not in (1,4) for n in budgets):
        raise ValueError("use trainer budgets 1 or 4")
    a,b = [json.loads((directory/(name+".json")).read_text()) for name in ("operators","divergence")]
    audit_divergence(a,b)
    audit_answers(build/"slie",model,[a["repeat"]])
    ids = q.encode(build/"slie",model,trial.DEVELOPMENT)
    _,labels,guards = reconstruct(ids,a["before"],a["repeat"],time.time()+1600)[1]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool, q.Engine(
            model,backend="metal",slots=64*(1+CLIENTS),concurrency=CLIENTS,public_prefix=PREFIX) as engine:
        d = q.Deployment(engine,q.SCOPE,mode="manual",max_requests_at_fit=CLIENTS)
        keys = [d.collect(r) for r in labels]
        replay = [d.collect(r) for r in guards]
        expected,_ = wave(d)
        count = 1
        def checked(start_fit=None):
            nonlocal count
            rows,timing = wave(d,start_fit)
            count += 1
            if rows!=expected or d.stats()["hits"]!=count*CLIENTS*64:
                raise RuntimeError("changed outputs or shared prefix reuse")
            return timing
        spawn = subprocess.Popen
        reports = []
        samples = []
        for index,threads in enumerate(budgets):
            prior_count = count
            baseline = [checked() for _ in range(16)]
            children = []
            def observe(*args,**kwargs):
                if kwargs["env"]["SLIE_THREADS"]!=str(threads):
                    raise RuntimeError("wrong trainer budget")
                child = spawn(*args,**kwargs)
                children.append(child)
                return child
            def fit():
                start = time.monotonic()
                candidate = d.fit_final_down(build/"slie-fit-down",model,Path(tmp)/f"fit-{index}",
                    keys,replay_keys=replay,requested=True,compact=True,fixed_norm=True,training_threads=threads)
                return candidate.digest,time.monotonic()-start
            jobs = []
            during = []
            with patch("slie_cpp.deployment.subprocess.Popen",observe):
                checked(lambda:jobs.append(pool.submit(fit)))
                while not jobs[0].done():
                    inside = bool(children) and children[0].poll() is None
                    timing = checked()
                    if inside and children[0].poll() is None:
                        during.append(timing)
                digest,elapsed = jobs[0].result()
            if len(children)!=1 or digest!=b["evidence"]["digest"]:
                raise RuntimeError("unexpected fit or artifact")
            after = [checked() for _ in range(8)]
            samples.append(dict(before=baseline,during=during,after=after))
            excluded = count-prior_count-len(baseline)-len(during)-len(after)
            reports.append(dict(threads=threads,excluded_waves=excluded,before=summary(baseline),during=summary(during),
                                after=summary(after),fit_seconds=elapsed,digest=digest))
            print(reports[-1],file=sys.stderr,flush=True)
        stats = d.stats()
        return dict(samples=samples,reports=reports,all_requests=count*CLIENTS,peak_active=stats["peak_active"],
                    cache_hits=stats["hits"],remaining=stats["resident"],version=stats["version"])


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:4]),list(map(int,sys.argv[4:]))),indent=2,allow_nan=False))
