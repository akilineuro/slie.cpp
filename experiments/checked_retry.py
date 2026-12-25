"""Offline paired retries. References never enter the generator or retriever."""
import json
import operator
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import formula_holdout as hold,short_panel as short
from experiments.short_cache import setup,batch,q
from experiments.formula_fit import encode
from slie_cpp.formula_checks import grid_verdict,parse,_value
from slie_cpp.bitwise_checks import verdict as bits

MODES = ("direct","cached","checked","adapter")
ORDERS = [tuple(MODES[(i+j)%4] for j in (0,1,3,2)) for i in range(4)]


def fixture(task,expressions):
    target,name,a,b,_ = task
    if isinstance(target,str):
        op = {"^":operator.xor,"&":operator.and_,"|":operator.or_}[target]
        return ("bits",a,b,[(x,y,op(x,y)) for x in (0,1) for y in (0,1)])
    expr = expressions[target]
    tree = parse("x","y",(expr+"\n").encode())
    # Synthetic integer extensions of the word problems. These outputs
    # simulate a trusted task-specific test provider.
    cases = [(x,y,_value(tree,dict(x=x,y=y))) for x in range(14,19) for y in range(7,12)]
    return ("grid",a,b,cases)


def verdict(contract,row):
    kind,a,b,cases = contract
    raw = bytes.fromhex(row["raw"])
    if kind=="grid":
        return grid_verdict(a,b,cases,raw)
    if kind!="bits":
        raise ValueError("unknown fixture")
    line,sep,_ = raw.partition(b"\n")
    return bits(a,b,cases,line.decode("ascii",errors="replace"),bool(sep))


def plan(build,model,source,fit):
    prior,render = setup(build,model,source,fit)
    groups = {prefix+"_"+name:rows for prefix,bank in (("first",hold.banks()),("second",short.panel()))
              for name,rows in bank.items()}
    exprs = {c:s for study in (hold,short) for s,c,_ in study.PRIMARY+study.CONFIRMATION}
    # Strip answer keys before any request enters the scheduler.
    items = [(None,*t[1:]) for t in sum(groups.values(),[])]
    contracts = {q.prompt(t):fixture(t,exprs) for t in sum(groups.values(),[])}
    rendered = {q.prompt(t):render(t,"cached") for t in items}
    examples = prior["examples"]
    texts = list(dict.fromkeys([*rendered,*rendered.values(),*examples]))
    ids = encode(build/"slie",model,texts)
    lengths = {s:len(v) for s,v in ids.items()}
    hits = {p:max([0]+[len(ids[e]) for e in examples if len(ids[e])<len(ids[p])
                      and ids[p][:len(ids[e])]==ids[e]]) for p in texts}
    return dict(model=prior["model"],digest=hold.DIGEST,examples=examples,contracts=contracts,
                orders=ORDERS,rendered=rendered,lengths=lengths,hits=hits,release=False,
                rule="direct failure only, require retry pass, keep all unknowns"),groups,items,render


def group_run(engine,slot,group,mode,contracts,render):
    start = time.perf_counter_ns()
    direct = batch(engine,group,"cached" if mode=="cached" else "direct",render)
    choices = []
    if mode in ("checked","adapter"):
        for t in group:
            p = q.prompt(t)
            if verdict(contracts[p],direct[p])=="fail" and (
                    mode=="adapter" or render(t,"cached")!=p):
                choices.append(t)
    retry = {}
    selected = []
    if choices:
        retry = batch(engine,choices,"cached" if mode=="checked" else "direct",render,
                      slot=slot if mode=="adapter" else 0)
        selected = [p for p,row in retry.items() if verdict(contracts[p],row)=="pass"]
    elapsed = (time.perf_counter_ns()-start)/1e6
    return dict(initial=direct,retry=retry,selected=selected,ms=elapsed)


def run(build,model,source,fit,out):
    spec,groups,items,render = plan(build,model,source,fit)
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec,indent=2))
    with q.Engine(model,backend="metal",q8=False,slots=1536,concurrency=4) as engine:
        for e in spec["examples"]:
            engine.add_metal_prefix(e)
        slot = engine._stage(fit/"candidate.slie",spec["digest"],q.BASE,final_down=True)
        for mode in MODES:
            group_run(engine,slot,items[:4],mode,spec["contracts"],render)
        with (out/"traces.jsonl").open("x") as f:
            for i,order in enumerate(ORDERS):
                prompts = items if i%2==0 else items[::-1]
                for mode in order:
                    before = engine.stats()
                    start = time.perf_counter_ns()
                    batches = [group_run(engine,slot,prompts[j:j+4],mode,spec["contracts"],render)
                               for j in range(0,len(items),4)]
                    ms = (time.perf_counter_ns()-start)/1e6
                    print(json.dumps(dict(i=i,mode=mode,before=before,after=engine.stats(),
                                          batches=batches,ms=ms)),file=f,flush=True)
                    print(i,mode,ms,flush=True)
        if not engine._retire(slot):
            raise ValueError("failed retirement")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
