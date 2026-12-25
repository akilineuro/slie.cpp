"""Compare private Metal KV retries with resubmission on the 96 mixed tasks."""
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter_ns

import stride_mixed as mixed
from stride_retry import ARMS,examples,r,check,slice_screen
from slie_cpp import retries

SOURCE = Path("runs/stride-mixed-01")
ORDER = (False,True,True,False)


def plan():
    prior = r.read(SOURCE/"plan.json")
    check(prior["tasks"]==json.loads(json.dumps(list(mixed.tasks()))),"task drift")
    files = [__file__,retries.__file__,r.c.__file__,os.environ["SLIE_LIBRARY"],r.MODEL,
             SOURCE/"plan.json",SOURCE/"base.json",*(SOURCE/f"{s}-retry.json" for s in ARMS),
             *ARMS.values(),slice_screen.__file__,mixed.__file__,mixed.trial.__file__]
    for p in (r.MODEL,*ARMS.values()):
        check(prior["inputs"][str(p)]==r.t.digest(p),"changed model")
    return dict(order=list(ORDER),inputs={str(p):r.t.digest(p) for p in files})


def measure(engine,slot,reuse):
    tasks = list(mixed.tasks())
    probes = list(map(examples,tasks))
    prompts = [t[-1] for t in tasks]
    def verify(i,line):
        status = slice_screen.screen(*tasks[i][2:4],line,probes[i])
        return dict(match="pass",wrong="fail",unsupported="unknown")[status]
    before = engine.stats()
    start = perf_counter_ns()
    rows = list(retries.first_lines(engine,prompts,width=16,verify=verify,
                alternative=lambda i:(slot,prompts[i]),reuse_prompt=reuse))
    elapsed = perf_counter_ns()-start
    after = engine.stats()
    check(not any(after[k] for k in ("resident","reserved","pending_prefill","active","queued")),"drain")
    return dict(ns=elapsed,processed=after["processed"]-before["processed"],rss=resource.getrusage(0).ru_maxrss,
                capacity=after["capacity"],bytes_per_token=after["bytes_per_token"],
                rows=[dict(i=row.index,accepted=row.accepted,line=row.line.hex(),
                    attempts=[[a.raw.hex(),a.tokens,a.prompt_tokens,a.cached_tokens] for a in row.attempts])
                    for row in rows])


def run(out):
    spec = plan()
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    with r.c.Engine(r.MODEL,backend="metal",slots=2048,concurrency=16) as engine:
        check(Path(engine._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
        for seed,path in ARMS.items():
            data = path.read_bytes()
            slot = engine._stage(path,data[-32:].hex(),data[88:120].hex(),final_down=True)
            try:
                list(retries.first_lines(engine,[t[-1] for t in list(mixed.tasks())[:16]],width=16))
                for i,reuse in enumerate(ORDER):
                    result = measure(engine,slot,reuse)
                    (out/f"{seed}-{i}.json").write_text(json.dumps(result))
                    print(seed,reuse,result["ns"]/1e9,result["processed"],flush=True)
            finally:
                check(engine._retire(slot),"retirement")


if __name__=="__main__":
    run(Path(sys.argv[1]))
