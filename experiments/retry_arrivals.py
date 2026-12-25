"""Open-loop host arrival test for independent checked code completions."""
from contextlib import ExitStack
import json
from pathlib import Path
from queue import Queue
import sys
from threading import Event,Thread
from time import perf_counter_ns

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.rolling_retries import q,setup,verdict,first_lines

POLICIES = {"four":(4,1),"group":(4,4),"eight":(8,1)}
RATES = (8,16,24)


def schedule():
    forward = [(rate,list(POLICIES)[(i+j)%3]) for i,rate in enumerate(RATES) for j in range(3)]
    return [(0,*p) for p in forward]+[(1,*p) for p in reversed(forward)]


def prepare(build,model,source,fit):
    spec,groups,items,render = setup(build,model,source,fit)
    spec.pop("width")
    spec.update(orders=schedule(),policies=POLICIES,arrival="fixed deadlines in independent thread",
                compare="enqueue to delivery p95 and backlog",queue_capacity=len(items)+1)
    return spec,groups,items,render


class Arrivals(Queue):
    def __init__(self,capacity):
        super().__init__(capacity)
        self.stamps = []

    def _put(self,item):
        # Under the queue lock, immediately before publication.
        if item is not None:
            self.stamps.append((perf_counter_ns(),self._qsize()+1))
        super()._put(item)


def exercise(engine,spec,items,render,rate,policy,*,deadlines=None,burst_width=None):
    width,refill = POLICIES[policy]
    inbox = Arrivals(spec["queue_capacity"])
    stop = Event()
    prompts = list(map(q.prompt,items))
    def check(i,raw):
        return verdict(spec["contracts"][prompts[i]],dict(raw=raw.hex()))
    def retry(i):
        text = render(items[i],"cached")
        return (0,text) if text!=prompts[i] else None
    def submit():
        try:
            for i,p in enumerate(prompts):
                due = start+(deadlines[i] if deadlines is not None else i*1_000_000_000//rate)
                if stop.wait(max(0,due-perf_counter_ns())/1e9):
                    return
                inbox.put_nowait(p)
        finally:
            inbox.put_nowait(None)

    def ms(ns):
        return (ns-start)/1e6
    def record(a):
        if a is not None:
            return dict(raw=a.raw.hex(),generated=a.tokens,prompt=a.prompt_tokens,hit=a.cached_tokens,
                        start=ms(a.submitted_ns),end=ms(a.finished_ns))
    rows = {}
    before = engine.stats()
    producer = Thread(target=submit)
    start = perf_counter_ns()+20_000_000
    producer.start()
    try:
        for result in first_lines(engine,inbox,width=width,refill=refill,burst_width=burst_width,verify=check,alternative=retry):
            ready = ms(perf_counter_ns())
            i = result.index
            arrival,depth = inbox.stamps[i]
            rows[prompts[i]] = dict(initial=record(result.initial),retry=record(result.retry),
                accepted=result.accepted,arrival=ms(arrival),depth=depth,
                admitted=ms(result.initial.submitted_ns),ready=ready)
        elapsed = ms(perf_counter_ns())
    finally:
        stop.set()
        producer.join()
    if len(rows)!=len(items) or inbox.unfinished_tasks or not inbox.empty():
        raise RuntimeError("arrival stream did not drain")
    return dict(rows=rows,ms=elapsed,before=before,after=engine.stats(),
                schedule="window" if policy=="group" else "rolling",mode="checked")


def run(build,model,source,fit,out):
    spec,groups,items,render = prepare(build,model,source,fit)
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec,indent=2))
    with ExitStack() as stack:
        engines = {}
        for width in (4,8):
            engine = stack.enter_context(q.Engine(model,backend="metal",q8=False,
                                        slots=spec["slots"],concurrency=width))
            engines[width] = engine
            for demo in spec["examples"]:
                engine.add_metal_prefix(demo)
        for policy,(width,_) in POLICIES.items():
            exercise(engines[width],spec,items[:8],render,24,policy)
        with (out/"events.jsonl").open("x") as f:
            for i,rate,policy in spec["orders"]:
                event = exercise(engines[POLICIES[policy][0]],spec,
                                 items if i==0 else items[::-1],render,rate,policy)
                print(json.dumps(dict(event,repeat=i,rate=rate,policy=policy)),file=f,flush=True)
                print(i,rate,policy,round(event["ms"]),flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
