"""Independent score and replay audit for the prospective membership panel."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_holdout import (VERSIONS,DOMAINS,ARITHMETIC,BITS,artifacts,
    specification,cases,rewrite,task,q,check,load,verify_cost)
from experiments.audit_membership_code import result
from experiments.membership_cycle import match,audit_answers
from experiments.analyze_formula import exact
from slie_cpp.bit_witness import check as bitcheck


def score(bank):
    panels={}
    for frame,render in (("original",task),("reworded",rewrite)):
        decisions={}
        for c in cases():
            p=q.prompt(render(c))
            decisions[p]=result(c,bank[p])
        complete={name for name,_,_ in DOMAINS if all(
            decisions[q.prompt(render(c))]=="pass" for c in cases() if c[1]==name)}
        panels[frame]=(decisions,complete)
    for name,items in (("arithmetic",ARITHMETIC),("bits",BITS)):
        decisions={}
        for t in items:
            p=q.prompt(t)
            raw=bytes.fromhex(bank[p]["raw"])
            ok=exact(t[2],t[3],t[0],raw) if name=="arithmetic" else bitcheck(t,raw).status=="equivalent"
            decisions[p]="pass" if ok else "unverified"
        panels[name]=(decisions,set())
    return panels


def compare(base,current):
    passed=True
    summary={}
    for panel,(old,previous) in base.items():
        new,complete=current[panel]
        check(old.keys()==new.keys(),"incomplete panel")
        lost=[k for k in old if old[k]=="pass" and new[k]!="pass"]
        gained=[k for k in old if old[k]!="pass" and new[k]=="pass"]
        counts=Counter(new.values())
        if panel in ("original","reworded"):
            passed &= len(complete)>len(previous)
        passed &= not lost and not counts["invalid"]
        summary[panel]=dict(counts=dict(counts),complete=sorted(complete),lost=lost,gained=gained)
    return passed,summary


def audit(build,model,library,source,cycle,replay,out):
    plan=load(out,"plan")
    costs=plan.pop("costs")
    check(plan==json.loads(json.dumps(specification(build,model,library,artifacts(source,cycle,replay)))),
          "changed plan or artifacts")
    for c,cost in zip(cases(),costs,strict=True):
        verify_cost(c,cost)
    prompts=set(plan["prompts"])
    records={}
    for arm in VERSIONS:
        for width in (4,1):
            bank=load(out,f"{arm}-{width}")
            check(bank.keys()==prompts,"missing results")
            records[arm,width]=bank
        match(records[arm,4],records[arm,1],prompts)
    after=load(out,"retired")
    check(after.keys()==prompts,"missing restored results")
    match(records["base",4],after,prompts)
    print("verified",audit_answers(build/"slie",model,[*records.values(),after]))
    base=score(records["base",4])
    reports={}
    for arm in VERSIONS:
        current=score(records[arm,4])
        passed,summary=compare(base,current)
        print(arm,"gate",passed)
        for panel,r in summary.items():
            print(panel,r["counts"],"complete",r["complete"],"gained",len(r["gained"]),"lost",len(r["lost"]))
        changes=sum(records[arm,4][p]["generated"]!=records["base",4][p]["generated"]
                    for p in [q.prompt(t) for t in (*ARITHMETIC,*BITS)])
        print("unrelated token changes",changes)
        reports[arm]=dict(gate=passed,panels=summary,unrelated_changes=changes)
    return reports


if __name__=="__main__":
    paths=list(map(Path,sys.argv[1:]))
    report=audit(*paths)
    (paths[-1]/"report.json").write_text(json.dumps(report,indent=2))
