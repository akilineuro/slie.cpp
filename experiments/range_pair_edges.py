"""Check both fixed starts and fixed stops for the same two target lengths."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_pair as trial
from experiments.range_pair_eval import pair_results
from experiments.range_pair import ARMS,t,ev,prompts

ORIGINS=tuple(820+11*k for k in range(10))
STARTS=tuple(i for x in ORIGINS for i in (x,x+7))
CASES=tuple((i,n) for i in STARTS for n in (1,8))


def blocks(x):
    return ((x,1),(x,8),(x+7,1),(x+7,8))


def summary(good):
    starts=pair_results(good,STARTS)
    stops={}
    complete={}
    for arm in ARMS:
        stops[arm]=[x+8 for x in ORIGINS if set(blocks(x)[1:3])<=good[arm]]
        complete[arm]=[x for x in ORIGINS if set(blocks(x))<=good[arm]]
    return dict(fixed_start=starts,fixed_stop=stops,complete=complete,
                totals={arm:len(good[arm]) for arm in ARMS},
                lost=sorted((good["base"]|good["previous"])-good["paired"]),
                gains=sorted(good["paired"]-(good["base"]|good["previous"])))


def collect(a,spec):
    b=a.action
    root=a.dest/"edges"/b
    root.mkdir(parents=True)
    (root/"protocol.json").write_text(json.dumps(spec))
    with t.r.Engine(a.model,backend=b,kv_format="bf16" if b=="metal" else "fp32",
                    slots=4096,concurrency=16) as e:
        prior=e._stage(a.root/"metal-learner"/"count.slie",spec["previous"],trial.ZERO)
        paired=e._stage(a.dest/"count.slie",spec["paired"],trial.ZERO)
        for name,slot in zip(ARMS,(0,prior,paired),strict=True):
            rows=t.collect(e,slot,"bare",None,12,prompts.question,CASES)
            (root/f"{name}.json").write_text(json.dumps(rows))
            print(b,name,sum(t.count_value(r)==n for r,(_,n) in zip(rows,CASES,strict=True)),flush=True)
        if not e._retire(paired) or not e._retire(prior):
            raise ValueError("adapter busy")
        if any(e.stats()[k] for k in ("queued","active","resident","reserved")):
            raise ValueError("undrained requests")
    (root/"manifest.json").write_text(json.dumps({p.name:t.fingerprint(p) for p in root.glob("*.json")}))


def audit(a,spec,b):
    root=a.dest/"edges"/b
    files=["protocol.json",*(arm+".json" for arm in ARMS)]
    if (t.read(root/"protocol.json")!=spec or
            t.read(root/"manifest.json")!={f:t.fingerprint(root/f) for f in files}):
        raise ValueError("changed paired controls")
    data={arm:t.read(root/(arm+".json")) for arm in ARMS}
    table=ev.pieces(a.model,{i for rows in data.values() for r in rows for i in r["tokens"]})
    good={}
    for arm,rows in data.items():
        good[arm]=set()
        for c,row in zip(CASES,rows,strict=True):
            ev.validate(row,table,prompts.question(c,"bare"),12,0)
            if t.count_value(row)==len(range(c[0],sum(c))):
                good[arm].add(c)
    return summary(good)


if __name__=="__main__":
    a=trial.args()
    if a.action=="fit":
        raise ValueError("this panel is evaluation only")
    if len(set(CASES))!=40 or set(STARTS)&{i for i,n in trial.HISTORY+trial.NEW}:
        raise ValueError("overlapping endpoints")
    design=trial.design(a)
    stats=trial.check(a,design)
    spec=dict(cases=[list(c) for c in CASES],model=design["model"],
              previous=design["previous"],paired=stats["adapter_id"])
    if a.action=="audit":
        print(json.dumps({b:audit(a,spec,b) for b in t.BACKENDS},indent=2))
    else:
        collect(a,spec)
