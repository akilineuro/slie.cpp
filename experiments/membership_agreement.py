"""Post-hoc analysis of order agreement. Never dispatch or train on this rule."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_order import ordered,analyze
from experiments.membership_holdout import cases,VERSIONS,q,check,digest,load
from experiments.membership_code import classify,audit_answers
from experiments.audit_membership_code import result
from experiments.membership_cycle import match


def agreement(c,rows):
    check(len(rows) in (2,4),"missing controls")
    choices=[classify(c,row) for row in rows]
    if len(set(choices))!=1 or choices[0]=="unknown":
        return "abstain"
    return result(c,rows[0])


def counts(bank):
    panels={name:Counter() for name in ("original","reworded","all")}
    for c in cases():
        answers=[]
        for w,name in enumerate(("original","reworded")):
            pair=[bank[q.prompt(ordered(c,bool(w),s))] for s in (False,True)]
            panels[name][agreement(c,pair)]+=1
            answers.extend(pair)
        panels["all"][agreement(c,answers)]+=1
    return panels


def audit(cli,model,holdout,order):
    plan=load(order,"plan")
    check(plan["source"]==digest(holdout/"plan.json") and
          plan["driver"]==digest(Path(__file__).with_name("membership_order.py")),"source drift")
    prior=load(holdout,"plan")
    check(prior["model"]==digest(model) and prior["cli"]==digest(cli),"model or CLI changed")
    inputs=[q.prompt(ordered(c,w,s)) for c in cases() for w in (False,True) for s in (False,True)]
    check(plan["inputs"]==inputs and len(set(inputs))==64,"prompt drift")
    records=[]
    for name in VERSIONS:
        a,b=load(order,name)
        check(a.keys()==b.keys()==set(inputs),"missing results")
        match(a,b,a.keys())
        original=load(holdout,name+"-4")
        match(a,original,a.keys() & original.keys())
        records.extend((a,b))
    after=load(order,"retired")
    check(after.keys()==records[0].keys(),"missing retired results")
    match(after,records[0],after.keys())
    print("traces",audit_answers(cli,model,[*records,after]))
    for name,bank in zip(VERSIONS,records[::2],strict=True):
        print(name)
        analyze(bank)
        print("agreement",counts(bank))


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
