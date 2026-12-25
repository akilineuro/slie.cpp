"""Local routing experiment with synthetic approvals and actual Qwen chat tokens."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

from metal_retrieval import make_prefix, FORMATS
from slie_cpp import Engine
from slie_cpp.deployment import BASE, Deployment, Evidence, Repair
from slie_cpp.server import chat_prompt

MODEL = Path("models/qwen.gguf")
COUNT = 8
N = 24


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def encode(text):
    result = subprocess.check_output(["build/slie","tokenize",MODEL,text,"--special"])
    return tuple(map(int,result.split()))


def prompts(length):
    def frame(text):
        return chat_prompt([dict(role="system",content=text)],generation=False)
    body,_ = make_prefix(length,lambda text: encode(frame(text)))
    public = frame(body)
    ids = encode(public)
    check(len(ids)==length,"unexpected public length")
    tasks = [chat_prompt([dict(role="system",content=body),
                          dict(role="user",content=f"Task {i:02d}. Count from 1 to 50, separated by commas.")])
             for i in range(N)]
    for prompt in tasks:
        tokens = encode(prompt)
        check(tokens[:length]==ids and length<len(tokens)<=length+64-COUNT,"unexpected chat framing")
    return public,tasks


def fixture(d, root):
    # Deliberately wrong answer to make a version mix-up observable.
    text = chat_prompt([dict(role="user",content="Task 00. Count from 1 to 50, separated by commas.")])
    tokens = encode(text+"9")
    check(tokens[:-1]==encode(text),"expected a single target token")
    expiry = time.time()+1800
    record = Repair("simulation",expiry,len(tokens)-1,tokens,True,True,True,True)
    candidate = d.fit("build/slie-fit",MODEL,root/"fixture.slie",[d.collect(record)])
    simulated = Evidence(candidate.digest,BASE,"simulation",expiry,6,2,.1,10,0,0.,100.,1<<30,
                         True,True,training_count=8,repaired_cases=2,training_losses=0,held_out_losses=0)
    return candidate,simulated


def reference(engine, version, tasks, length):
    keys = {engine._submit(version,p,COUNT,special=True):i for i,p in enumerate(tasks)}
    ids = [[] for _ in tasks]
    for _ in range(128):
        for event in engine.tick():
            check(event.cached_tokens==length,"reference miss")
            ids[keys[event.id]].append(event.token)
            if event.finish:
                keys.pop(event.id)
        if not keys:
            return ids
    raise RuntimeError("reference failed to drain")


def run(root, backend, fmt, length):
    public,tasks = prompts(length)
    page = 64 if backend=="metal" else 16
    slots = length + (N+1)*64
    start = time.perf_counter()
    with Engine(MODEL,backend=backend,kv_format=fmt,public_prefix=public,public_prefix_special=True,
                slots=slots,kv_bytes=slots*FORMATS[fmt],concurrency=N+1) as engine:
        warm = time.perf_counter()-start
        d = Deployment(engine,"simulation",mode="assisted",min_canaries=1,canary_every=2,
                       max_p95_ms=120000)
        candidate,evidence = fixture(d,root)
        base = reference(engine,0,tasks,length)
        v = engine._stage(candidate.path,candidate.digest,BASE)
        adapted = reference(engine,v,tasks,length)
        engine._retire(v)
        distinguishable = sum(x[0]!=y[0] for x,y in zip(base,adapted))
        check(distinguishable==N,"ambiguous version fixture")
        before = d.stats()
        start = time.perf_counter()
        d.stage(candidate,evidence,approved=True)
        stage = time.perf_counter()-start
        check(d.stats()["reserved"]==length,"duplicate public KV")
        jobs = {}
        done = []
        requests = []
        trace = []
        start = time.perf_counter()
        def submit(i, target, count=COUNT):
            key = d.submit(tasks[i],count,special=True)
            result = []
            jobs[key] = (target[i][:count],result)
            requests.append(dict(key=key,task=i,head="base" if target is base else "adapted",
                                 count=count,submitted_tick=len(trace),tokens=result))
        def tick():
            then = time.perf_counter()
            events = d.tick()
            elapsed = time.perf_counter()-then
            for event in events:
                want,got = jobs[event.id]
                check(event.cached_tokens==length,"public cache miss")
                got.append(event.token)
                check(got==want[:len(got)],"wrong version output")
                if event.finish:
                    check(got==want,"incomplete output")
                    done.append(jobs.pop(event.id)[1])
            state = d.stats()
            check(state["resident"]<=state["reserved"]<=slots,"KV bound")
            trace.append(dict(seconds=elapsed,events=len(events),emitted=[e.id for e in events],since_start=time.perf_counter()-start,
                              **{k:state[k] for k in ("resident","reserved","active","queued","version")}))
            return state
        for i in range(N):
            submit(i,adapted if i%2==0 else base)
        submitted = time.perf_counter()-start
        for _ in range(64):
            state = tick()
            if all(got for _,got in jobs.values()):
                break
        check(state["active"]==N and not done and all(g for _,g in jobs.values()),"initial cohort")
        first = trace[-1]["since_start"]
        submit(0,adapted,1)
        for _ in range(8):
            state = tick()
            if state["version"]==candidate.digest:
                break
        check(state["active"]==N and state["version"]==candidate.digest,("promotion under load",state,base[0],adapted[0]))
        submit(1,adapted)
        d.incident(candidate.digest)
        check(d.stats()["version"]==BASE and d.stats()["rollbacks"]==1,"rollback")
        submit(0,base)
        check(d.stats()["queued"]==2,"expected both admissions to await dispatch")
        for _ in range(128):
            state = tick()
            if not jobs:
                break
        check(len(done)==N+3 and not jobs and not state["active"] and not state["queued"],"drain")
        check(state["resident"]==state["reserved"]==length,"leaked private pages")
        hits = state["hits"]-before["hits"]
        check(hits==length*len(done),"unexpected reused tokens")
        return dict(backend=backend,format=fmt,length=length,adapter=candidate.digest,setup_s=warm,
                    stage_s=stage,submission_s=submitted,all_first_s=first,total_s=trace[-1]["since_start"],
                    matched=len(done),distinct=distinguishable,hits=hits,peak_slots=max(t["resident"] for t in trace),
                    capacity=slots,page=page,base=base,adapted=adapted,trace=trace,requests=requests)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend",choices=("metal","cpu"),default="metal")
    parser.add_argument("--lengths",type=int,nargs="+",choices=(512,8192,32704),default=[512])
    parser.add_argument("--format",choices=FORMATS,default="fp32")
    args = parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir="runs",prefix="chat-rollout-"))
    print(out,flush=True)
    with MODEL.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    for length in args.lengths:
        with tempfile.TemporaryDirectory() as temp:
            data = run(Path(temp),args.backend,args.format,length)
        data["model_sha256"] = digest
        (out/f"{length}.json").write_text(json.dumps(data,indent=2))
        print({k:v for k,v in data.items() if k not in ("trace","base","adapted","requests")},flush=True)
