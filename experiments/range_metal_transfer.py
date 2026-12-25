"""Independent count-only controls after adding Metal BF16 capture."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_count_fit as fit,range_length_eval as ev,range_count as prompts
from experiments.range_count_eval import changes

t=fit.t
ARMS=("base","dual","triple")
CASES=tuple((i,n) for i in (603,609,693,699,710,998) for n in (*t.LENGTHS,3,17))


def setup(a):
    if set(i for i,n in CASES)&set(i for i,n in t.CASES+fit.FRESH):
        raise ValueError("reused starts")
    paths=[]
    versions={}
    for name,metal in zip(ARMS[1:],(False,True)):
        opt=SimpleNamespace(model=a.model,tenth=a.tenth,out=a.root/"full",count=a.root/"count",metal_capture=metal,
                            dest=a.root/("metal-learner" if metal else "learner"))
        spec=fit.design(opt)
        versions[name]=fit.check(opt,spec)["adapter_id"]
        paths.append(opt.dest/"count.slie")
    if len(set(versions.values()))!=2:
        raise ValueError("missing comparison arm")
    return dict(cases=[list(c) for c in CASES],model=spec["model"],versions=versions),paths


def collect(a,spec,paths):
    b=a.action
    dest=a.dest/b
    dest.mkdir(parents=True)
    (dest/"protocol.json").write_text(json.dumps(spec))
    with t.r.Engine(a.model,backend=b,kv_format="bf16" if b=="metal" else "fp32",
                    slots=4096,concurrency=16) as engine:
        slots=[0]+[engine._stage(p,spec["versions"][name],fit.ZERO)
                   for p,name in zip(paths,ARMS[1:],strict=True)]
        for name,slot in zip(ARMS,slots,strict=True):
            rows=t.collect(engine,slot,"bare",None,12,prompts.question,CASES)
            (dest/f"{name}.json").write_text(json.dumps(rows))
            print(b,name,sum(t.count_value(r)==n for r,(_,n) in zip(rows,CASES)),flush=True)
        if not all(engine._retire(slot) for slot in slots[1:]):
            raise ValueError("adapter busy")
        if any(engine.stats()[k] for k in ("active","queued","reserved","resident")):
            raise ValueError("KV still held")
    (dest/"manifest.json").write_text(json.dumps({p.name:t.fingerprint(p) for p in dest.glob("*.json")}))


def audit(a,spec,b):
    folder=a.dest/b
    files=["protocol.json",*(name+".json" for name in ARMS)]
    if (t.read(folder/"protocol.json")!=spec or
            t.read(folder/"manifest.json")!={f:t.fingerprint(folder/f) for f in files}):
        raise ValueError("changed transfer panel")
    raw={name:t.read(folder/(name+".json")) for name in ARMS}
    table=ev.pieces(a.model,{i for rows in raw.values() for row in rows for i in row["tokens"]})
    correct={}
    for name,rows in raw.items():
        good=set()
        for c,row in zip(CASES,rows,strict=True):
            ev.validate(row,table,prompts.question(c,"bare"),12,0)
            if t.count_value(row)==len(range(c[0],sum(c))):
                good.add(c)
        correct[name]=good
    def report(panel):
        return dict(by_arm={name:len(set(panel)&cases) for name,cases in correct.items()},
                    vs_dual=changes(panel,correct["dual"],correct["triple"]),
                    vs_base=changes(panel,correct["base"],correct["triple"]))
    return dict(familiar=report([c for c in CASES if c[1] in t.LENGTHS]),
                novel=report([c for c in CASES if c[1] not in t.LENGTHS]),
                by_length={n:report([c for c in CASES if c[1]==n]) for n in sorted({c[1] for c in CASES})})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--tenth",type=Path,default=Path("runs/digits/full"))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--action",choices=(*t.BACKENDS,"audit"),required=True)
    a=p.parse_args()
    a.dest=a.root/"metal-transfer"
    s,paths=setup(a)
    if a.action=="audit":
        print(json.dumps({b:audit(a,s,b) for b in t.BACKENDS},indent=2))
    else:
        collect(a,s,paths)
