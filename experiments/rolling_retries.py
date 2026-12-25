"""Paired barrier versus completion-order first-line scheduling on Metal."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.checked_retry import group_run,plan,q,verdict
from slie_cpp.retries import first_lines

ARMS = ("direct","checked","adapter")
MODES = [(arm,schedule) for arm in ARMS for schedule in ("barrier","rolling")]
ORDERS = [[MODES[(i+j)%6] for j in (0,1,5,2,4,3)] for i in range(6)]


REFILLS = ("barrier","rolling","pair","window")
REFILL_ORDERS = [[("checked",REFILLS[(i+j)%4]) for j in (0,1,3,2)] for i in range(4)]


def setup(build,model,source,fit,refills=False):
    spec,groups,items,render = plan(build,model,source,fit)
    spec.update(orders=REFILL_ORDERS if refills else ORDERS,width=4,slots=1536,arrival="all at sweep start",
                require_same_tokens=True,compare="mean sweep and burst p95")
    return spec,groups,items,render


def sweep(engine,slot,items,mode,schedule,contracts,render,width):
    before = engine.stats()
    start = perf_counter_ns()
    rows = {}

    def ms(ns):
        return (ns-start)/1e6

    if schedule=="barrier":
        for i in range(0,len(items),width):
            admitted = ms(perf_counter_ns())
            batch = group_run(engine,slot,items[i:i+width],mode,contracts,render)
            ready = ms(perf_counter_ns())
            for p,initial in batch["initial"].items():
                rows[p] = dict(initial=initial,retry=batch["retry"].get(p),
                               accepted=p in batch["selected"],admitted=admitted,ready=ready)
    else:
        def check(index,raw):
            return verdict(contracts[q.prompt(items[index])],dict(raw=raw.hex()))

        def retry(index):
            task = items[index]
            p = q.prompt(task)
            if mode=="adapter":
                return slot,p
            text = render(task,"cached")
            return (0,text) if text!=p else None

        def record(a):
            if a is None:
                return None
            return dict(raw=a.raw.hex(),generated=a.tokens,prompt=a.prompt_tokens,
                        hit=a.cached_tokens,start=ms(a.submitted_ns),end=ms(a.finished_ns))

        options = {} if mode=="direct" else dict(verify=check,alternative=retry)
        refill = {"rolling":1,"pair":2,"window":width}[schedule]
        for result in first_lines(engine,map(q.prompt,items),width=width,refill=refill,**options):
            p = q.prompt(items[result.index])
            rows[p] = dict(initial=record(result.initial),retry=record(result.retry),
                           accepted=result.accepted,admitted=ms(result.initial.submitted_ns),
                           ready=ms(perf_counter_ns()))
    elapsed = ms(perf_counter_ns())
    return dict(mode=mode,schedule=schedule,rows=rows,ms=elapsed,before=before,after=engine.stats())


def run(build,model,source,fit,out,*,refills=False):
    spec,groups,items,render = setup(build,model,source,fit,refills)
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec,indent=2))
    with q.Engine(model,backend="metal",q8=False,slots=spec["slots"],concurrency=spec["width"]) as engine:
        for e in spec["examples"]:
            engine.add_metal_prefix(e)
        slot = engine._stage(fit/"candidate.slie",spec["digest"],q.BASE,final_down=True)
        for mode,schedule in (spec["orders"][0] if refills else MODES):
            sweep(engine,slot,items[:8],mode,schedule,spec["contracts"],render,spec["width"])
        with (out/"events.jsonl").open("x") as f:
            for i,order in enumerate(spec["orders"]):
                prompts = items[::-1] if i%2 else items
                for mode,schedule in order:
                    event = sweep(engine,slot,prompts,mode,schedule,spec["contracts"],render,spec["width"])
                    print(json.dumps(dict(event,repeat=i)),file=f,flush=True)
                    print(i,mode,schedule,round(event["ms"]),flush=True)
        if not engine._retire(slot):
            raise ValueError("failed retirement")


if __name__=="__main__":
    refills = sys.argv[-1]=="--refills"
    run(*map(Path,sys.argv[1:-1] if refills else sys.argv[1:]),refills=refills)
