"""Exploratory replay ablation from the same rank-four parent."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_cycle import (training,check_fit,match,summary,fresh,fixtures,
    task,q,check,digest,audit_answers,payload,result,audit,verify_cost)


def expanded(prior):
    train,guards=training(prior)
    for c in fixtures():
        p=q.prompt(task(c))
        if c[0]=="confirmation" and result(c,prior[p])=="pass":
            guards[p]=prior[p]["generated"]
    check(len(guards)==23,"wrong replay coverage")
    return train,guards


def run(build,model,source,cycle,out):
    out.mkdir(mode=0o700,exist_ok=False)
    def load(folder,name):
        return json.loads((folder/(name+".json")).read_text())
    old,new=list(fixtures()),list(fresh())
    reference=load(cycle,"plan")
    check(reference["driver"]==digest(Path(__file__).with_name("membership_cycle.py"))
          and reference["source"]==digest(source/"plan.json")
          and reference["cases"]==list(map(list,new)),"changed cycle")
    for c,cost in zip(new,reference["costs"],strict=True):
        verify_cost(c,cost)
    parent=load(source,"fit")["info"]["adapter_id"]
    check(parent==reference["parent"],"wrong parent")
    tasks=[task(c) for c in old+new]
    keys={q.prompt(t) for t in tasks}
    banks={}
    with q.Engine(model,slots=2048,backend="metal",q8=False,concurrency=4) as engine:
        audit(build,model,engine._lib._name,source)
        for name in ("base","parent","child"):
            a,b=load(cycle,name)
            check(a.keys()==b.keys()==keys,"missing prior prompts")
            match(a,b,keys)
            audit_answers(build/"slie",model,[a,b])
            banks[name]=a
        prior=load(source,"candidate-direct-4")
        match(prior,banks["parent"],prior)
        train,guards=expanded(prior)
        check(train==reference["train"] and all(guards[p]==v for p,v in reference["guards"].items()),
              "repair target or existing protection changed")
        body,counts=payload(build/"slie",model,train,guards)
        spec=dict(parent=parent,source=digest(cycle/"plan.json"),driver=digest(__file__),
                  input_sha256=hashlib.sha256(body).hexdigest(),counts=counts,train=train,guards=guards,
                  exploratory=True,release=False)
        (out/"plan.json").write_text(json.dumps(spec))
        path=out/"expanded.slie"
        start=time.monotonic()
        data=subprocess.check_output([build/"slie-fit-down",model,path,"--parent",source/"candidate.slie",
                   "--seed","42","--share-prefix","--batch-suffixes","--no-loss-stop"],input=body,timeout=600)
        info=dict(line.split("\t") for line in data.decode().splitlines())
        check_fit(path,info,parent,counts)
        (out/"fit.json").write_text(json.dumps(dict(info=info,seconds=time.monotonic()-start)))
        print("expanded",info,flush=True)
        slot=engine._stage(path,info["adapter_id"],parent,final_down=True)
        try:
            a=q.trace(engine,slot,tasks,4)
            b=q.trace(engine,slot,tasks[::-1],1)
        finally:
            check(engine._retire(slot),"retire failed")
        match(a,b,keys)
        after=q.trace(engine,0,tasks,4)
        match(after,banks["base"],keys)
        print("extra traces",audit_answers(build/"slie",model,[a,b,after]))
        (out/"expanded.json").write_text(json.dumps([a,b]))
        (out/"retired.json").write_text(json.dumps(after))
    for group,cases in (("original",old),("reused contrast",new)):
        hits,complete,counts=summary(cases,a)
        print(group,len(hits),complete,counts)
        for name,bank in banks.items():
            baseline=summary(cases,bank)[0]
            print("versus",name,"gains",len(hits-baseline),"losses",len(baseline-hits))
    print("corrected",train.keys()<=summary(old,a)[0])


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
