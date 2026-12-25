"""Jointly learn a new comma projection and repair the existing endpoint."""
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_intermediate as previous,range_joint as joint,range_joint_eval as ev
from experiments.range_guard_audit import partition
from experiments.range_retention import r,read,results,BACKENDS
from experiments.range_decisions import TEXT
from experiments.range_prefix_probe import first_error


def panels():
    return dict(starts=[(i,8,True) for i in range(160,176)],
                lengths=[(i,n,True) for n in (1,15) for i in range(8)],
                both=[(i,1 if i%2==0 else 15,True) for i in range(176,192)])


def answer(c):
    return str(list(range(c[0],c[0]+c[1])))


def select(groups,errors,successes):
    train = set(groups["correct"]) | errors
    guards = set(groups["preserve"])
    if train & (guards|set(groups["disagree"])):
        raise ValueError("conflicting decision")
    for c in successes:
        y = answer(c)
        for k in (len(y)-1,y.rindex(",")):
            if (c,k) not in train and (c,k) not in groups["disagree"]:
                guards.add((c,k))
    if {answer(c)[k] for c,k in train}!={",","]"}:
        raise ValueError("missing punctuation repairs")
    return sorted(train),sorted(guards)


def design(a):
    prior = dict(previous.design(a),rectified=True)
    a.dest = a.sixth/"rectified"
    stats = ev.check(a,prior)
    reports = {b:read(a.sixth/f"all-{b}.json") for b in BACKENDS}
    groups = partition(prior["intermediate"],reports)
    if any(s["changed"] for s in groups["summary"].values()):
        raise ValueError("sixth candidate changed probed decisions")
    last = sum(prior["fresh"].values(),[])
    history = ev.history(prior)+[(last,80)]
    required,errors,successes = {},set(),set()
    for b in BACKENDS:
        score = ev.score(a,prior,b)
        missed = set(score["lost"]+score["unrepaired"])
        old = {}
        for j,(cases,limit) in enumerate(history):
            name = "child" if j==len(history)-1 else f"history{j}"
            rows = read(a.dest/f"{b}-{name}.json")
            old.update(zip(cases,rows,strict=True))
        found = {c for c,row in old.items() if row["ok"]}
        successes |= found
        keep = set(prior["required"][b])|found
        for arm in ("base","parent"):
            keep |= results(read(a.dest/f"{b}-{arm}.json"),last)
        required[b] = sorted(keep)
        for row in reports[b]:
            if row["observed"] is None:
                continue
            c = tuple(row["case"])
            if c not in missed:
                raise ValueError("unexpected failure")
            prefix,want,got = first_error(c,old[c])
            if (row["expected"],row["observed"],row["candidate"]["choice"],row["offset"])!=(want,got,got,len(prefix)):
                raise ValueError("failed to reproduce first error")
            errors.add((c,len(prefix)))
            missed.remove(c)
        if missed:
            raise ValueError("missing probe")
    train,guards = select(groups,errors,successes)
    fresh = panels()
    all_cases = sum([cases for cases,_ in history],[])+sum(fresh.values(),[])
    if len({r.prompt(*c) for c in all_cases})!=368:
        raise ValueError("overlap")
    return dict(parent=stats["adapter_id"],history=history,train=train,guards=guards,
                required=required,previous_repairs=[c for c,k in prior["train"]],
                disagreements=groups["disagree"],fresh=fresh,max_fresh=80,
                rule="retain all historical and fresh control successes, complete all old and new repairs, "
                     "gain over both controls in every fresh group")


def encode(a,spec):
    records = spec["train"]+spec["guards"]
    texts = [s for c,k in records for s in (r.prompt(*c),answer(c))]
    raw = subprocess.check_output([a.build/"slie","tokenize-batch",a.model,"--special"],
          input="".join(t.encode().hex()+"\n" for t in texts).encode())
    ids = [list(map(int,line.split())) for line in raw.splitlines()]
    lines = []
    for (c,k),x,y in zip(records,ids[::2],ids[1::2],strict=True):
        if not x or not 0<k<len(y) or "".join(TEXT[t] for t in y)!=answer(c):
            raise ValueError("unexpected tokenization")
        lines.append(" ".join(map(str,[len(x)+k,*x,*y[:k+1]]))+"\n")
    if len(set(lines))!=len(lines):
        raise ValueError("duplicate prefix")
    return "".join(lines).encode()


def fit(a,spec):
    data = encode(a,spec)
    a.dest.mkdir(parents=True)
    (a.dest/"protocol.json").write_text(json.dumps(spec))
    (a.dest/"input.txt").write_bytes(data)
    print("training",len(spec["train"]),"replay",len(spec["guards"]),flush=True)
    raw = subprocess.check_output([a.build/"slie-fit",a.model,a.dest/"growth.slie","--grow-refit",
        "--parent",a.sixth/"rectified/joint.slie","--dual-precision","--protect-last",str(len(spec["guards"]))],input=data)
    stats = dict(line.split("\t") for line in raw.decode().splitlines())
    (a.dest/"fit.json").write_text(json.dumps(stats))
    print(stats,flush=True)


if __name__=="__main__":
    a = joint.arguments(intermediate=True)
    a.sixth = Path("runs/intermediate")
    spec = design(a)
    a.dest = a.destination
    if a.action=="fit":
        fit(a,spec)
    else:
        from experiments.range_growth_eval import run
        run(a,spec)
