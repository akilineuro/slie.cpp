"""Audit verified membership completions without evaluating generated source."""
import ast
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_code import (SPLITS,MODES,fixtures,make_plan,values,answer,
    scan,indexed,reference,q,task,check,classify,source_rows,payload,verify,audit_answers)


def verify_cost(case,cost):
    keys,queries=values(case)
    expected=reference(keys,queries)
    check(scan(keys,queries)==expected,"list oracle disagreement")
    if case[4]=="nested":
        try:
            indexed(keys,queries)
        except TypeError:
            check(cost=="invalid set" and answer(case)=="scan","invalid nested evidence")
            return
        raise ValueError("expected unhashable input")
    check(indexed(keys,queries)==expected,"set oracle disagreement")
    winner=answer(case)
    other="indexed" if winner=="scan" else "scan"
    check(len(cost)==6 and all(set(row)=={"scan","indexed"} and
          0<2*row[winner]<row[other]<math.inf for row in cost),"ambiguous speed label")


def result(case,row):
    method=classify(case,row)
    if method=="unknown":
        return method
    # Reparse the accepted line inside the function. Only the two reviewed
    # ASTs are admissible. Dispatch to the local implementation by AST type.
    text=bytes.fromhex(row["raw"]).split(b"\n")[0].decode()
    body=ast.parse(q.prompt(task(case))+text).body[0].body
    check(len(body)==2 and isinstance(body[-1],ast.Return),"unexpected statement")
    node=body[-1].value
    if isinstance(node,ast.Name) and node.id==case[2]:
        fn=scan
    elif (isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="set"
          and len(node.args)==1 and not node.keywords and isinstance(node.args[0],ast.Name)
          and node.args[0].id==case[2]):
        fn=indexed
    else:
        raise ValueError("unexpected lookup")
    check(fn.__name__==method,"parser disagreement")
    keys,queries=values(case)
    try:
        actual=fn(keys,queries)
    except TypeError:
        check(case[4]=="nested" and method=="indexed","unexpected exception")
        return "invalid"
    check(actual==reference(keys,queries),"wrong filtering behavior")
    return "pass" if method==answer(case) else "slow"


def score(bank,split):
    cases=[c for c in fixtures() if c[0]==split]
    decisions={(c[1],c[5]):result(c,bank[q.prompt(task(c))]) for c in cases}
    hits={key for key,v in decisions.items() if v=="pass"}
    pairs={name for name,demand in hits if demand=="few" and (name,"many") in hits}
    counts={v:list(decisions.values()).count(v) for v in ("pass","slow","invalid","unknown")}
    return hits,pairs,counts


def assess(base,current):
    gain=loss=0
    for split in SPLITS:
        old,previous,_=base[split]
        hits,pairs,_=current[split]
        loss+=len(old-hits)
        if split!="fit" and len(pairs)>len(previous):
            gain+=1
    return loss==0 and gain==2


def audit(build,model,library,out):
    def read(name):
        return json.loads((out/(name+".json")).read_text())
    plan=read("plan")
    costs=plan.pop("costs")
    check(plan==json.loads(json.dumps(make_plan(build,model,library))),"plan drift")
    for c,cost in zip(fixtures(),costs,strict=True):
        verify_cost(c,cost)
    prompts={q.prompt(task(c)) for c in fixtures()}
    banks={}
    records=[]
    def match(rows,replayed):
        check(rows.keys()==replayed.keys()==prompts,"missing prompts")
        check(all(rows[p][k]==replayed[p][k] for p in prompts for k in ("raw","generated")),
              "replay mismatch")
    for name in ("base","candidate"):
        for mode in MODES:
            key=name+"-"+mode
            first,second=(read(f"{key}-{w}") for w in (4,1))
            match(first,second)
            banks[key]=first
            records.extend((first,second))
    direct=banks["base-direct"]
    retired=read("retired")
    match(direct,retired)
    print("verified traces",audit_answers(build/"slie",model,[*records,retired]))
    fit=read("fit")
    body,counts=payload(build/"slie",model,*source_rows(direct))
    check(counts==fit["counts"] and hashlib.sha256(body).hexdigest()==fit["input_sha256"],
          "trainer input differs")
    verify(out/"candidate.slie",fit["info"],counts)
    tables={name:{s:score(bank,s) for s in SPLITS} for name,bank in banks.items()}
    base=tables["base-direct"]
    for name,table in tables.items():
        print(name,"gate",assess(base,table))
        for split,(hits,pairs,counts) in table.items():
            old=base[split][0]
            print(split,counts,"pairs",len(pairs),"gains",len(hits-old),"losses",len(old-hits))
    return tables


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
