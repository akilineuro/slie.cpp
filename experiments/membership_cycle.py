"""Post-hoc repair of one nested-list regression, with fresh type contrasts."""
from pathlib import Path
import hashlib
import json
import math
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_code import (fixtures,task,target,evidence,payload,check,q,
                                          digest,audit_answers)
from experiments.audit_membership_code import audit,result,verify_cost

FRESH=(("coordinates","pairs",192),("bounds","ranges",224),
       ("offsets","deltas",256),("connections","arcs",288),
       ("windows","spans",336),("locations","positions",368))


def fresh():
    for name,keys,n in FRESH:
        for kind,demand in (("pair","many"),("nested","many"),("pair","few")):
            yield "fresh",name,keys,n,kind,demand


def training(records):
    train,guards={},{}
    for case in fixtures():
        if case[0]=="confirmation":
            continue
        p=q.prompt(task(case))
        verdict=result(case,records[p])
        if verdict=="pass":
            guards[p]=records[p]["generated"]
        elif verdict=="invalid":
            train[p]=target(case)
    check(len(train)==1 and len(guards)==16,"unexpected repair population")
    return train,guards


def check_fit(path,info,parent,counts):
    raw=path.read_bytes()
    check(len(raw)>32 and hashlib.sha256(raw[:-32]).digest()==raw[-32:]
          and raw[-32:].hex()==info["adapter_id"] and info["parent_id"]==parent
          and int(info["targets"])==counts["span"] and int(info["protected_rows"])==counts["keep"]
          and 0<=float(info["training_nll"])<float(info["initial_nll"])<math.inf
          and 0<=float(info["max_drift"])<1e-4,"invalid child fit")


def summary(cases,bank):
    outcomes={q.prompt(task(c)):result(c,bank[q.prompt(task(c))]) for c in cases}
    hits={p for p,v in outcomes.items() if v=="pass"}
    complete=sum(all(q.prompt(task(c)) in hits for c in cases if c[1]==name)
                 for name in {c[1] for c in cases})
    return hits,complete,{k:list(outcomes.values()).count(k) for k in ("pass","slow","invalid","unknown")}


def match(first,second,keys):
    check(all(first[p][k]==second[p][k] for p in keys for k in ("raw","generated")),"trace drift")


def run(build,model,source,out):
    out.mkdir(mode=0o700,exist_ok=False)
    read=lambda f:json.loads((source/f).read_text())
    prior=read("candidate-direct-4.json")
    parent=read("fit.json")["info"]["adapter_id"]
    old,new=list(fixtures()),list(fresh())
    tasks=[task(c) for c in old+new]
    keys={q.prompt(t) for t in tasks}
    check(len(keys)==len(tasks)==45,"duplicate cases")
    costs=[evidence(c) for c in new]
    for c,cost in zip(new,costs,strict=True):
        verify_cost(c,cost)
    with q.Engine(model,slots=2048,backend="metal",q8=False,concurrency=4) as engine:
        audit(build,model,engine._lib._name,source)
        train,guards=training(prior)
        body,counts=payload(build/"slie",model,train,guards)
        plan=dict(parent=parent,source=digest(source/"plan.json"),driver=digest(__file__),
                  cases=new,costs=costs,train=train,guards=guards,counts=counts,
                  input_digest=hashlib.sha256(body).hexdigest(),release=False,
                  gate="fix lost case, preserve all previous successes of both versions, gain complete fresh triples over both")
        (out/"plan.json").write_text(json.dumps(plan))
        path=out/"child.slie"
        start=time.monotonic()
        data=subprocess.check_output([build/"slie-fit-down",model,path,"--parent",source/"candidate.slie",
                    "--seed","42","--share-prefix","--batch-suffixes","--no-loss-stop"],input=body,timeout=600)
        info=dict(line.split("\t") for line in data.decode().splitlines())
        check_fit(path,info,parent,counts)
        (out/"fit.json").write_text(json.dumps(dict(info=info,seconds=time.monotonic()-start)))
        print("child",info,flush=True)
        banks={}
        for name in ("base","parent","child"):
            slot=0
            if name=="parent":
                slot=engine._stage(source/"candidate.slie",parent,q.BASE,final_down=True)
            if name=="child":
                slot=engine._stage(path,info["adapter_id"],parent,final_down=True)
            try:
                a=q.trace(engine,slot,tasks,4)
                b=q.trace(engine,slot,tasks[::-1],1)
            finally:
                if slot:
                    check(engine._retire(slot),"retire failed")
            check(a.keys()==b.keys()==keys,"missing results")
            match(a,b,keys)
            if name!="child":
                reference=prior if name=="parent" else read("base-direct-4.json")
                match(a,reference,reference.keys())
            print(name,"traces",audit_answers(build/"slie",model,[a,b]),flush=True)
            (out/(name+".json")).write_text(json.dumps([a,b]))
            banks[name]=a
        after=q.trace(engine,0,tasks,4)
        match(after,banks["base"],keys)
        (out/"retired.json").write_text(json.dumps(after))
    passed=True
    for group,cases in (("reused",old),("fresh",new)):
        results={k:summary(cases,v) for k,v in banks.items()}
        for name,(hits,complete,counts) in results.items():
            print(group,name,len(hits),complete,counts)
        child,complete,_=results["child"]
        for name in ("base","parent"):
            hits,n,_=results[name]
            print(group,"versus",name,"gains",len(child-hits),"losses",len(hits-child))
            passed &= not (hits-child) and (group!="fresh" or complete>n)
        if group=="reused":
            passed &= train.keys()<=child
    print("gate",passed)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
