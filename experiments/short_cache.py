"""Matched first-line retrieval, cache and direct evaluation on resident Metal."""
from contextlib import ExitStack
from itertools import permutations
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.short_panel import panel
from experiments.formula_retrieval import nearest,encode,q,tasks
from experiments.formula_holdout import plan as previous

MODES = ("direct","retrieval","cached")
ORDERS = list(permutations(MODES))


def setup(build,model,source,fit):
    prev = previous(build,model,source,fit)
    repairs = json.loads((fit/"fit.json").read_text())["training"]
    sources = {q.prompt(t):t[-1] for _,_,_,t,_ in tasks() if q.prompt(t) in repairs}
    examples = {key:key+repairs[key]+"\n" for key in sources}
    def render(t,mode):
        key = nearest(t[-1],sources) if mode!="direct" else None
        return examples.get(key,"")+q.prompt(t)
    groups = panel()
    items = sum(groups.values(),[])
    rendered = {q.prompt(t):render(t,"cached") for t in items}
    texts = list(dict.fromkeys([*rendered,*rendered.values(),*examples.values()]))
    ids = encode(build/"slie",model,texts)
    lengths = {p:len(seq) for p,seq in ids.items()}
    if len(examples)!=7 or not all(0<lengths[s]<64 for s in examples.values()):
        raise ValueError("invalid short examples")
    hits = {p:max([0]+[lengths[e] for e in examples.values()
           if lengths[e]<lengths[s] and ids[s][:lengths[e]]==ids[e]]) for p,s in rendered.items()}
    return dict(groups=groups,examples=list(examples.values()),rendered=rendered,hits=hits,
                lengths=lengths,orders=ORDERS,model=prev["model"],width=4,slots=1536,
                goals=["primary","confirmation"],losses=0,require_identical_tokens=True,
                compare="mean sweep time",release=False),render


def batch(engine,group,mode,render,*,slot=0):
    pending,rows = {},{}
    start = time.perf_counter_ns()
    for t in group:
        p = q.prompt(t)
        pending[engine._submit(slot,render(t,mode),16)] = p
        rows[p] = dict(generated=[],raw=bytearray())
    for _ in range(128):
        events = engine.tick()
        now = (time.perf_counter_ns()-start)/1e6
        for event in events:
            p = pending[event.id]
            row = rows[p]
            if not row["generated"]:
                row.update(first=now,prompt=event.prompt_tokens,hit=event.cached_tokens)
            if (row["prompt"],row["hit"])!=(event.prompt_tokens,event.cached_tokens):
                raise ValueError("inconsistent event")
            row["generated"].append(event.token)
            row["raw"].extend(event.piece)
            if event.finish or b"\n" in event.piece:
                if not event.finish and not engine.cancel(event.id):
                    raise ValueError("late cancellation")
                row.update(end=now,raw=row["raw"].hex())
                del pending[event.id]
        if not pending:
            return rows
    raise RuntimeError("did not drain")


def run(build,model,source,fit,out):
    spec,render = setup(build,model,source,fit)
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec,indent=2))
    items = sum(spec["groups"].values(),[])
    width = spec["width"]
    with ExitStack() as stack:
        def open_engine():
            return stack.enter_context(q.Engine(model,slots=spec["slots"],concurrency=width,
                                                backend="metal",q8=False))
        plain,cached = open_engine(),open_engine()
        start = time.perf_counter_ns()
        for example in spec["examples"]:
            if cached.add_metal_prefix(example)!=spec["lengths"][example]:
                raise ValueError("tokenization drift")
        warm_ms = (time.perf_counter_ns()-start)/1e6
        engines = dict(direct=plain,retrieval=plain,cached=cached)
        for mode,engine in engines.items():
            batch(engine,items[:width],mode,render)
        with (out/"sweeps.jsonl").open("x") as f:
            for i,order in enumerate(ORDERS):
                prompts = items[::-1] if i%2 else items
                for mode in order:
                    engine = engines[mode]
                    before = engine.stats()
                    rows = {}
                    start = time.perf_counter_ns()
                    for j in range(0,len(items),width):
                        rows.update(batch(engine,prompts[j:j+width],mode,render))
                    elapsed = (time.perf_counter_ns()-start)/1e6
                    event = dict(mode=mode,repeat=i,rows=rows,ms=elapsed,before=before,
                                 after=engine.stats(),warm_ms=warm_ms)
                    print(json.dumps(event),file=f,flush=True)
                    print(i,mode,elapsed,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
