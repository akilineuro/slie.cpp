"""Rebuild verified training inputs and test on larger lists with a second oracle."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_trial import (panel,tasks,spec,SEEDS,NAMES,ARITHMETIC,BITS,
    check,validate,audit_answers,q,payload,verify,examples,oracle,slice_checks)
from experiments.analyze_formula import exact
from slie_cpp.bit_witness import check as bitcheck


def alternate(op,n,k):
    items=list(range(n))
    head=items[:k]
    rest=items[k:]
    first=items[:n-k]
    last=items[n-k:]
    if op=="drop_tail": out=first
    elif op=="tail": out=last
    elif op=="left": out=rest+head
    elif op=="right": out=last+first
    elif op=="reverse_head": out=list(reversed(head))+rest
    elif op=="reverse_tail": out=first+list(reversed(last))
    elif op=="skip": out=rest[::2]
    elif op=="back": out=list(reversed(head))
    elif op=="stride": out=head[::2]
    elif op=="flip": out=list(reversed(rest))
    else: raise ValueError("unknown operation")
    return tuple(out)


def status(t,bank):
    raw=bytes.fromhex(bank[q.prompt(t)]["raw"])
    if t in ARITHMETIC:
        return "pass" if exact(t[2],t[3],t[0],raw) else "unverified"
    if t in BITS:
        return "pass" if bitcheck(t,raw).status=="equivalent" else "unverified"
    return slice_checks.verify(t[2],t[3],raw,lambda n,k:alternate(t[0],n,k),limit=64).status


def compare(base,test):
    panels={s:panel(s) for s,*_ in NAMES}
    panels.update(arithmetic=ARITHMETIC,bits=BITS)
    passed=True
    for name,group in panels.items():
        before=[status(t,base) for t in group]
        after=[status(t,test) for t in group]
        gains=[t[0] if name in ("primary","confirmation","fit") else t[1]
               for t,x,y in zip(group,before,after) if x!="pass" and y=="pass"]
        losses=[t[0] if name in ("primary","confirmation","fit") else t[1]
                for t,x,y in zip(group,before,after) if x=="pass" and y!="pass"]
        passed &= not losses and (name not in ("primary","confirmation") or bool(gains))
        print(name,dict(Counter(before)),dict(Counter(after)),"gains",gains,"losses",losses)
    return passed


def audit(build,model,library,out):
    def read(name):
        return json.loads((out/(name+".json")).read_text())
    check(read("plan")==json.loads(json.dumps(spec(build,model,library))),"plan changed")
    for t in panel("fit"):
        for n in range(65):
            for k in range(n+1):
                check(oracle(t[0],n,k)==alternate(t[0],n,k),"oracle mismatch")
    base=read("base")
    validate(base,tasks())
    attempts=[read(f"sample-{i}") for i in range(len(SEEDS))]
    for pair in attempts:
        validate(pair,panel("fit"))
    train,guards=examples(base[0],[p[0] for p in attempts])
    for p,target in train.items():
        t=next(t for t in panel("fit") if q.prompt(t)==p)
        check(status(t,base[0])=="wrong" and status(t,{p:dict(raw=target.encode().hex())})=="pass",
              "repair does not generalize to larger domain")
        print("repair",t[0],target.strip())
    all_records=[*base,*(r for pair in attempts for r in pair)]
    if not train:
        print("no fit",audit_answers(build/"slie",model,all_records))
        return False
    fit=read("fit")
    body,counts=payload(build/"slie",model,train,guards)
    check(counts==fit["counts"] and hashlib.sha256(body).hexdigest()==fit["input_digest"],"fit changed")
    verify(out/"candidate.slie",fit["info"],counts)
    candidate=read("candidate")
    restored=read("retired")
    validate(candidate,tasks())
    validate((base[0],restored),tasks())
    print("traces",audit_answers(build/"slie",model,[*all_records,*candidate,restored]))
    passed=compare(base[0],candidate[0])
    print("gate",passed)
    return passed


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
