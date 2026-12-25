"""Fixed-rate checked retries under concurrent CPU fitting in isolated processes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import resource
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter_ns as clock

from stride_reuse import ARMS,r,check,examples,mixed,slice_screen,retries,plan
import stride_residual as residual
from experiments.retry_arrivals import Arrivals

ORDER = (False,True,True,False)
N = 480
PERIOD = 400_000_000
BURST = 8
DELAY = 2_000_000_000
REF = Path("runs/stride-reuse-01/101-1.json")


def spec():
    prior = plan()
    check(prior==r.read(REF.parent/"plan.json"),"changed retry inputs")
    old,bodies,_ = residual.setup()
    check(old==r.read(ARMS[17].parent/"plan.json"),"changed fit inputs")
    return dict(inputs=prior,fit=old,driver=r.t.digest(__file__),reference=r.t.digest(REF),
                producer=r.t.digest(sys.modules[Arrivals.__module__].__file__),
                order=list(ORDER),n=N,period=PERIOD,burst=BURST,delay=DELAY),bodies[17]


def rss(who=resource.RUSAGE_SELF):
    return resource.getrusage(who).ru_maxrss


def measure(out,fit,body):
    tasks = list(mixed.tasks())
    ids = [(i*37)%len(tasks) for i in range(N)]
    prompts = [tasks[i][-1] for i in ids]
    probes = [examples(t) for t in tasks]
    def verify(i,line):
        t = ids[i]
        status = slice_screen.screen(*tasks[t][2:4],line,probes[t])
        return dict(match="pass",wrong="fail",unsupported="unknown")[status]

    with r.c.Engine(r.MODEL,backend="metal",slots=2048,concurrency=16) as engine:
        check(Path(engine._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
        data = ARMS[101].read_bytes()
        slot = engine._stage(ARMS[101],data[-32:].hex(),data[88:120].hex(),final_down=True)
        try:
            list(retries.first_lines(engine,prompts[:16],width=16))
            inbox = Arrivals(N+1)
            stop = Event()
            rows,samples = [],[]
            before = engine.stats()
            initial = rss()
            def produce():
                try:
                    for i,prompt in enumerate(prompts):
                        due = origin+(i//BURST)*PERIOD
                        if stop.wait(max(0,due-clock())/1e9):
                            break
                        inbox.put_nowait(prompt)
                finally:
                    inbox.put_nowait(None)

            def trainer():
                if stop.wait(max(0,origin+DELAY-clock())/1e9):
                    return None
                result = residual.train(out,17,body)
                result["rss"] = rss(resource.RUSAGE_CHILDREN)
                return result

            native = engine.tick
            def observed():
                events = native()
                state = engine.stats()
                samples.append([clock(),state["active"],state["queued"],state["resident"],
                                state["reserved"],rss()])
                return events
            engine.tick = observed
            with ThreadPoolExecutor(max_workers=1) as pool:
                origin = clock()+100_000_000
                job = pool.submit(trainer) if fit else None
                producer = Thread(target=produce)
                producer.start()
                try:
                    for row in retries.first_lines(engine,inbox,width=16,verify=verify,
                            alternative=lambda i:(slot,prompts[i]),reuse_prompt=True):
                        end = clock()
                        i = row.index
                        rows.append(dict(index=i,arrival=inbox.stamps[i],submitted=row.initial.submitted_ns,
                            end=end,record=dict(i=ids[i],accepted=row.accepted,line=row.line.hex(),
                                attempts=[[a.raw.hex(),a.tokens,a.prompt_tokens,a.cached_tokens] for a in row.attempts])))
                    check(not inbox.unfinished_tasks and inbox.empty() and len(rows)==N,"stream incomplete")
                    result = job.result() if job else None
                finally:
                    stop.set()
                    producer.join()
            residual.save(out,"load",dict(before=before,after=engine.stats(),origin=origin,fit=result,
                                           initial=initial,rows=rows,samples=samples))
        finally:
            check(engine._retire(slot),"retirement")


def main(root):
    check(os.environ.get("SLIE_THREADS")=="4" and sys.platform=="darwin","environment")
    if len(sys.argv)==3:
        out = root/sys.argv[2]
        out.mkdir(mode=0o700)
        measure(out,ORDER[int(sys.argv[2])],(root/"payload").read_bytes())
        return
    manifest,body = spec()
    root.mkdir(mode=0o700,exist_ok=False)
    residual.save(root,"plan",manifest)
    (root/"payload").write_bytes(body)
    for i,fit in enumerate(ORDER):
        subprocess.run([sys.executable,__file__,root,str(i)],timeout=240,check=True)
        print(i,fit,"complete",flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
