"""Verify per-request routing against two independently executed controls."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_routing import (q,task,rewrite,cases,load,plan,artifacts,check,
    verify_cost,POLICIES,ARITHMETIC,BITS,DOMAINS)
from experiments.audit_membership_code import result
from experiments.membership_cycle import match,audit_answers
from experiments.analyze_formula import exact
from slie_cpp.bit_witness import check as bitcheck


def expected(policy):
    selected=set()
    if policy=="global":
        selected.update(q.prompt(t) for t in (*ARITHMETIC,*BITS))
    for c in cases():
        is_tuple=c[4]=="pair"
        if (policy in ("topic","global") or policy=="typed" and is_tuple
                or policy=="repeated" and is_tuple and c[5]=="many"):
            selected.update(q.prompt(f(c)) for f in (task,rewrite))
    return selected


def validate_routes(policy,record,spec,base,full):
    inputs=set(spec["inputs"])
    chosen=expected(policy)
    check(inputs==record["routes"].keys()==record["rows"].keys(),"incomplete routes")
    for p in inputs:
        target=spec["adapter"] if p in chosen else q.BASE
        check(record["routes"][p]==target,"unexpected model assignment")
    match(record["rows"],base,inputs-chosen)
    match(record["rows"],full,chosen)


def unrelated(bank):
    hits=set()
    for t in (*ARITHMETIC,*BITS):
        p=q.prompt(t)
        raw=bytes.fromhex(bank[p]["raw"])
        if t in BITS:
            valid=bitcheck(t,raw).status=="equivalent"
        else:
            valid=exact(t[2],t[3],t[0],raw)
        if valid:
            hits.add(p)
    return hits


def assess(bank,base):
    kept=unrelated(bank)
    previous=unrelated(base)
    passed=not (previous-kept)
    report=dict(unrelated=len(kept),lost_unrelated=len(previous-kept))
    for name,f in (("original",task),("rewritten",rewrite)):
        def decisions(data):
            return {(c[1],c[4],c[5]):result(c,data[q.prompt(f(c))]) for c in cases()}
        def complete(d):
            return sum(all(d[n,k,v]=="pass" for k in ("pair","nested") for v in ("few","many"))
                       for n,_,_ in DOMAINS)
        old,new=decisions(base),decisions(bank)
        losses=sum(old[k]=="pass" and v!="pass" for k,v in new.items())
        passed &= not losses and "invalid" not in new.values() and complete(new)>complete(old)
        report[name]=dict(counts=dict(Counter(new.values())),complete=complete(new),losses=losses,
                          gains=sum(old[k]!="pass" and v=="pass" for k,v in new.items()))
    return dict(gate=passed,**report)


def audit(build,model,lib,source,cycle,replay,out):
    spec=load(out,"plan")
    costs=spec.pop("costs")
    check(spec==json.loads(json.dumps(plan(build,model,lib,artifacts(source,cycle,replay)["expanded"]))),
          "plan mismatch")
    for c,cost in zip(cases(),costs,strict=True):
        verify_cost(c,cost)
    data={(p,w):load(out,f"{p}-{w}") for w in (4,1) for p in POLICIES}
    base=data["base",4]["rows"]
    full=data["global",4]["rows"]
    for (p,w),record in data.items():
        validate_routes(p,record,spec,base,full)
    restored=load(out,"retired")
    check(restored.keys()==base.keys(),"missing restored results")
    match(restored,base,base.keys())
    print("verified traces",audit_answers(build/"slie",model,[*(r["rows"] for r in data.values()),restored]))
    for p in POLICIES:
        print(p,len(expected(p)),assess(data[p,4]["rows"],base))


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
