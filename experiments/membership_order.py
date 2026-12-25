"""Cross wording with option order on the already evaluated membership holdout."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_holdout import cases,rewrite,task,artifacts,VERSIONS,q,load,check,digest
from experiments.audit_membership_holdout import audit,match,audit_answers,result
from experiments.membership_code import classify


def flip(t):
    keys=t[2]
    a,b=f"{keys} or set({keys})",f"set({keys}) or {keys}"
    text=t[-1]
    check(text.count(a)+text.count(b)==1,"unrecognized option text")
    return (*t[:-1],text.replace(a,b) if a in text else text.replace(b,a))


def ordered(c,wording,set_first):
    t=rewrite(c) if wording else task(c)
    return t if wording==set_first else flip(t)


def analyze(bank):
    for wording in (False,True):
        answers=[]
        for set_first in (False,True):
            decisions=[]
            for c in cases():
                p=q.prompt(ordered(c,wording,set_first))
                row=bank[p]
                decisions.append((classify(c,row),result(c,row)))
            answers.append(decisions)
            print("rewrite",wording,"set first",set_first,dict(Counter(v for _,v in decisions)))
        pairs=Counter((a[0],b[0]) for a,b in zip(*answers,strict=True))
        print("list first to set first",dict(pairs))


def run(build,model,source,cycle,replay,holdout,out):
    out.mkdir(mode=0o700,exist_ok=False)
    files=artifacts(source,cycle,replay)
    sweep=[ordered(c,w,s) for c in cases() for w in (False,True) for s in (False,True)]
    keys=set(map(q.prompt,sweep))
    check(len(keys)==len(sweep)==64,"missing variants")
    with q.Engine(model,slots=2048,backend="metal",q8=False,concurrency=4) as engine:
        audit(build,model,engine._lib._name,source,cycle,replay,holdout)
        spec=dict(source=digest(holdout/"plan.json"),driver=digest(__file__),
                  inputs=list(map(q.prompt,sweep)),exploratory=True,release=False)
        (out/"plan.json").write_text(json.dumps(spec))
        for name in VERSIONS:
            slot=engine._stage(*files[name],final_down=True) if name!="base" else 0
            try:
                a=q.trace(engine,slot,sweep,4)
                b=q.trace(engine,slot,sweep[::-1],1)
            finally:
                if slot:
                    check(engine._retire(slot),"retire failed")
            check(a.keys()==b.keys()==keys,"incomplete results")
            match(a,b,keys)
            prior=load(holdout,name+"-4")
            check(len(keys & prior.keys())==32,"missing original cases")
            match(a,prior,keys & prior.keys())
            print(name,"verified",audit_answers(build/"slie",model,[a,b]),flush=True)
            (out/(name+".json")).write_text(json.dumps([a,b]))
            analyze(a)
        restored=q.trace(engine,0,sweep,4)
        match(restored,load(out,"base")[0],keys)
        print("restored",audit_answers(build/"slie",model,[restored]))
        (out/"retired.json").write_text(json.dumps(restored))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
