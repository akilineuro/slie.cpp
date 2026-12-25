"""Check the fixed-rank fit, then compare history and untouched range inputs."""
import hashlib
import json
import math
import struct

from experiments import range_joint as trial
from experiments.range_copy_eval import errors,starts
from experiments.range_trace import WATCH
from experiments import range_decisions
from experiments.range_retention import r,read,results


def check(a,spec):
    folder = a.dest
    if read(folder/"protocol.json")!=json.loads(json.dumps(spec)):
        raise ValueError("protocol changed")
    data,count = trial.encode(a,spec)
    if data!=(folder/"input.txt").read_bytes():
        raise ValueError("input changed")
    parent = (a.previous/"copy.slie").read_bytes()
    child = (folder/"joint.slie").read_bytes()
    stats = read(folder/"fit.json")
    prefix = f"project-v1/{count}/dual-q8-float-v1/positive-v1/margin-v1/q8/fp32/r1/a1/gap0.25/sweeps1024\n"
    digest = hashlib.sha256(prefix.encode()+data).hexdigest()
    minimum_rank = 0 if spec.get("rectified") else 1
    mode = "refit-rectified-v1" if spec.get("rectified") else "refit-tokens-v1"
    if spec.get("rectified") and not 0<int(stats["rectified_limits"])<=20*count:
        raise ValueError("missing inactive constraints")
    digest = hashlib.sha256(f"{mode}/{parent[-32:].hex()}/{digest}".encode()).hexdigest()
    if stats.get("active_qr")=="1":
        revision = 2 if int(stats.get("max_qr_passes","32"))>32 else 1
        digest = hashlib.sha256(f"active-qr-v{revision}/{digest}".encode()).hexdigest()
    expected = dict(refit_rank="10",positive_margin="1",dual_precision="1",
                    targets=str(2*len(spec["train"])),examples=str(len(spec["train"])+count),
                    protected_targets=str(2*count),adapter_id=child[-32:].hex(),
                    recipe_id=digest,parent_id=parent[-32:].hex())
    if (any(stats.get(k)!=v for k,v in expected.items()) or child[:56]!=parent[:56]
            or child[56:88].hex()!=digest or child[88:120]!=parent[-32:]
            or child[-32:]!=hashlib.sha256(child[:-32]).digest() or len(child)!=len(parent)
            or child[120+896*40:-32]!=parent[120+896*40:-32]
            or not 0<=float(stats["max_protected_logit_drift"])<=1e-5
            or not 0<float(stats["training_nll"])<float(stats["initial_nll"])<math.inf
            or not minimum_rank<=int(stats["protected_rank"])<=2*count):
        raise ValueError("joint adapter or provenance mismatch")
    targets = {int(row.split()[-1]) for row in data.splitlines()[:len(spec["train"])]}
    for i in range(10):
        begin = 120+i*896*4
        end = begin+896*4
        if not all(map(math.isfinite,struct.unpack_from("<896f",child,begin))):
            raise ValueError("nonfinite feature")
        if child[begin:end]!=parent[begin:end] and not any(
                struct.unpack_from("<f",parent,120+896*40+(t*10+i)*4)[0]==1 for t in targets):
            raise ValueError("unrelated projection changed")
    return stats


def judge(required,history,train,groups):
    report = dict(lost=sorted(required-history),required=len(required),history=len(history),
                  repaired=len(train&history),unrepaired=sorted(train-history),groups={})
    passed = required<=history and train<=history
    for name,(base,parent,child) in groups.items():
        gains = child-(base|parent)
        lost = (base|parent)-child
        report["groups"][name] = dict(base=len(base),parent=len(parent),child=len(child),
                                      gains=sorted(gains),lost=sorted(lost))
        passed = passed and bool(gains) and not lost
    report["passed"] = passed and set(groups)==set(trial.panels())
    return report


def history(spec):
    panels = [(cases,48) for cases in trial.HISTORY]
    if "additional" in spec:
        panels.append((spec["additional"],80))
    return panels


def replay_outcomes(entries,old):
    counts = {}
    for case,k in entries:
        i,n,_ = case
        expected = str(list(range(i,i+n)))
        label = "comma" if expected[k]=="," else "carry"
        group = counts.setdefault(label,dict(earlier=0,same=0,later=0,correct=0))
        row = old[case]
        if row["ok"]:
            status = "correct"
        elif not row["text"].startswith(expected[:k]):
            status = "earlier"
        elif row["text"].startswith(expected[:k+1]):
            status = "later"
        else:
            status = "same"
        group[status] += 1
    return counts


def score(a,spec,backend):
    def load(label,limit):
        rows = read(a.dest/f"{backend}-{label}.json")
        for row in rows:
            range_decisions.validate(row,limit)
        return rows
    old = {}
    successes = set()
    for i,(cases,limit) in enumerate(history(spec)):
        rows = load(f"history{i}",limit)
        successes |= results(rows,cases)
        old.update(zip(cases,rows,strict=True))
    fresh = sum(spec["fresh"].values(),[])
    answers = [load(label,spec["max_fresh"]) for label in ("base","parent","child")]
    controls = [results(arm,fresh) for arm in answers]
    groups = {k:[s&set(cases) for s in controls] for k,cases in spec["fresh"].items()}
    train = {case for case,pos in spec["train"]}
    report = judge(set(spec["required"][backend]),successes,train,groups)
    if "intermediate" in spec:
        report["intermediate"] = replay_outcomes(spec["intermediate"],old)
        report["historical_errors"] = errors(list(old.values()),list(old))
    report["fresh_changes"] = range_decisions.transitions(answers[1],answers[2])
    for label,ending in (("end",True),("start",False)):
        cases = [c for c,pos in spec["train"] if (pos=="end")==ending]
        rows = [old[c] for c in cases]
        report[label] = dict(total=len(cases),openings=len(starts(rows)),shapes=errors(rows,cases))
    return report


def run(a,spec):
    stats = check(a,spec)
    if a.action=="audit":
        reports = {b:score(a,spec,b) for b in trial.BACKENDS}
        print(json.dumps(dict(passed=all(v["passed"] for v in reports.values()),reports=reports),indent=2))
        return
    collect(a,spec,stats,history(spec),a.previous/"copy.slie",a.dest/"joint.slie")


def collect(a,spec,stats,historical,parent_path,child_path):
    prefix = r.chat_prompt([dict(role="system",content=r.SYSTEM)],generation=False)
    with r.Engine(a.model,backend=a.action,kv_format="bf16" if a.action=="metal" else "fp32",
                  public_prefix=prefix,public_prefix_special=True,slots=4096,concurrency=16) as engine:
        parent = engine._stage(parent_path,stats["parent_id"],read(parent_path.parent/"fit.json")["parent_id"])
        child = engine._stage(child_path,stats["adapter_id"],stats["parent_id"])
        panels = [(f"history{i}",child,cases,limit) for i,(cases,limit) in enumerate(historical)]
        fresh = sum(spec["fresh"].values(),[])
        panels += [(k,v,fresh,spec["max_fresh"]) for k,v in (("base",0),("parent",parent),("child",child))]
        for label,version,cases,limit in panels:
            rows = r.evaluate(engine,version,cases,max_tokens=limit,watch=WATCH)
            print(a.action,label,len(results(rows,cases)),len(starts(rows)),flush=True)
            with (a.dest/f"{a.action}-{label}.json").open("x") as f:
                json.dump(rows,f)
        if not engine._retire(child) or not engine._retire(parent):
            raise RuntimeError("failed to retire isolated versions")
        s = engine.stats()
        if s["reserved"]!=64 or s["resident"]!=64 or s["active"] or s["queued"]:
            raise RuntimeError("failed to return to pinned prefix")
