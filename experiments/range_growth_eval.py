"""Verify the grown adapter, immutable parent columns and complete answers."""
import hashlib
import json
import math
import struct
from experiments import range_growth as trial,range_joint_eval as ev,range_decisions as decisions
from experiments.range_retention import read,results,BACKENDS


def verify_factors(parent,child):
    h,v,old = struct.unpack_from("<III",parent,8)
    new = old+1
    if (child[:16]!=parent[:16] or child[:8]!=b"SLIEPOS2" or child[24:56]!=parent[24:56]
            or struct.unpack_from("<If",child,16)!=(new,float(new))
            or len(child)!=152+4*new*(h+v) or len(parent)!=152+4*old*(h+v)):
        raise ValueError("unexpected model or dimensions")
    source = memoryview(parent)[120+h*old*4:-32].cast("f")
    grown = memoryview(child)[120+h*new*4:-32].cast("f")
    bracket = list(source[60*old:61*old]).index(1.)
    for i in range(old):
        if source[i::old]!=grown[i::new]:
            raise ValueError("modified previous output")
        begin = 120+h*i*4
        if (child[begin:begin+4*h]!=parent[begin:begin+4*h])!=(i==bracket):
            raise ValueError("wrong existing projection changed")
    if any(x!=float(i==11) for i,x in enumerate(grown[old::new])):
        raise ValueError("expected one new comma output")
    a = memoryview(child)[120:120+h*new*4].cast("f")
    if not all(map(math.isfinite,a)) or not any(a[-h:]):
        raise ValueError("invalid input projection")


def check(a,spec):
    data = trial.encode(a,spec)
    if (read(a.dest/"protocol.json")!=json.loads(json.dumps(spec))
            or (a.dest/"input.txt").read_bytes()!=data):
        raise ValueError("changed experiment inputs")
    stats = read(a.dest/"fit.json")
    parent = (a.sixth/"rectified/joint.slie").read_bytes()
    child = (a.dest/"growth.slie").read_bytes()
    count,total = len(spec["guards"]),len(spec["train"])
    guards = 2*(count+sum(trial.answer(c)[k]=="]" for c,k in spec["train"]))
    prefix = f"project-v1/{count}/dual-q8-float-v1/positive-v1/margin-v1/q8/fp32/r1/a1/gap0.25/sweeps1024\n"
    digest = hashlib.sha256(prefix.encode()+data).hexdigest()
    digest = hashlib.sha256(f"grow-refit-v1/{spec['parent']}/{digest}".encode()).hexdigest()
    if stats.get("active_qr")=="1":
        version = 2 if int(stats.get("max_qr_passes",32))>32 else 1
        digest = hashlib.sha256(f"active-qr-v{version}/{digest}".encode()).hexdigest()
    required = dict(parent_rank="10",added_rank="1",refit_rank="11",dual_precision="1",positive_margin="1",
                    protected_targets=str(2*count),targets=str(2*total),examples=str(total+count),
                    guarded_targets=str(guards),recipe_id=digest,parent_id=spec["parent"],adapter_id=child[-32:].hex())
    if (any(stats.get(k)!=v for k,v in required.items()) or child[56:88].hex()!=digest
            or child[88:120]!=parent[-32:] or parent[-32:].hex()!=spec["parent"]
            or any(hashlib.sha256(blob[:-32]).digest()!=blob[-32:] for blob in (parent,child))
            or not 0<=float(stats["max_protected_logit_drift"])<=1e-5
            or not .99999<=float(stats["min_guard_margin"])<math.inf
            or not 0<float(stats["training_nll"])<float(stats["initial_nll"])<math.inf
            or not 0<=int(stats["protected_rank"])<=2*count or not 0<int(stats["rectified_limits"])<=2*count):
        raise ValueError("invalid growth fit or lineage")
    verify_factors(parent,child)
    return stats


def score(a,spec,b):
    def arm(name,cases,limit):
        rows = read(a.dest/f"{b}-{name}.json")
        for row in rows:
            decisions.validate(row,limit)
        return rows,results(rows,cases)
    old,correct = {},set()
    for i,(cases,limit) in enumerate(spec["history"]):
        rows,passed = arm(f"history{i}",cases,limit)
        correct |= passed
        old.update(zip(cases,rows,strict=True))
    fresh = sum(spec["fresh"].values(),[])
    answers = [arm(name,fresh,spec["max_fresh"]) for name in ("base","parent","child")]
    groups = {k:[passed&set(cases) for rows,passed in answers] for k,cases in spec["fresh"].items()}
    new = {c for c,k in spec["train"]}
    previous = set(spec["previous_repairs"])
    report = ev.judge(set(spec["required"][b]),correct,new|previous,groups)
    report["new_repairs"] = [len(new&correct),len(new)]
    report["old_repairs"] = [len(previous&correct),len(previous)]
    report["disagreements"] = ev.replay_outcomes(spec["disagreements"],old)
    report["decisions"] = []
    for c,k in spec["train"]:
        text = old[c]["text"]
        expected = trial.answer(c)
        position = next((j for j,(x,y) in enumerate(zip(expected,text)) if x!=y),
                        min(len(expected),len(text)))
        status = ("complete" if old[c]["ok"] else "earlier" if position<k else
                  "later" if position>k else "same")
        report["decisions"].append(dict(case=c,target=k,want=expected[k],status=status,
                                        first_error=None if old[c]["ok"] else position))
    report["fresh_shapes"] = {label:ev.errors(rows,fresh)
                              for label,(rows,_) in zip(("base","parent","child"),answers,strict=True)}
    report["fresh_changes"] = decisions.transitions(answers[1][0],answers[2][0])
    return report


def run(a,spec):
    stats = check(a,spec)
    if a.action=="audit":
        reports = {b:score(a,spec,b) for b in BACKENDS}
        print(json.dumps(dict(passed=all(v["passed"] for v in reports.values()),reports=reports),indent=2))
    else:
        ev.collect(a,spec,stats,spec["history"],a.sixth/"rectified/joint.slie",a.dest/"growth.slie")
