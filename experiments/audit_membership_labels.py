"""Reconstruct choices and check every paired order before reporting transfer."""
from pathlib import Path
import hashlib
import json
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_labels import (CASES, SPLITS, ORDERS, CONTEXT, panel, check,
    selected, digest, fit_rows, payload, verify, encode, winner)


def validate_scores(pair,rows,tokens):
    a,b=pair
    check(a.keys()==b.keys()==rows.keys(),"missing scores")
    largest=0.
    for key in rows:
        for rec in (a[key],b[key]):
            check(type(rec["greedy"]) is int and rec["greedy"]>=0 and len(rec["scores"])==2
                  and all(type(x) in (int,float) and math.isfinite(x) for x in rec["scores"]),
                  "invalid scores")
            if rec["greedy"] in tokens:
                check(rec["scores"][tokens.index(rec["greedy"])]==max(rec["scores"]),"greedy conflict")
        largest=max(largest,max(abs(x-y) for x,y in zip(a[key]["scores"],b[key]["scores"])))
        check(a[key]["greedy"]==b[key]["greedy"] and selected(a[key])==selected(b[key])
              and largest<1e-3,"unstable result")
    return largest


def method_margin(records,mode,i):
    # Signed in favor of building a set. Reverse the sign when A means set.
    margins=[]
    for k,(swap,_) in enumerate(ORDERS):
        a,b=records[f"{mode}/{i}/{k}"]["scores"]
        margins.append(a-b if swap else b-a)
    return sum(margins)/len(margins)


def summarize(records,rows,tokens,mode,split):
    hits=set()
    stable=set()
    greedy=valid=first=label_a=wrong=0
    for i in range(6*split,6*split+6):
        outcomes=[]
        for k,(swap,reverse) in enumerate(ORDERS):
            key=f"{mode}/{i}/{k}"
            label=rows[key]["label"]
            check(label==winner(CASES[i][2])^swap,"wrong expected label")
            answer=selected(records[key])
            greedy+=records[key]["greedy"]==tokens[label]
            valid+=records[key]["greedy"] in tokens
            first+=answer==(swap^reverse)
            label_a+=answer==0
            outcomes.append(answer)
            if answer==label:
                hits.add((i,k))
        if all((i,k) in hits for k in range(4)):
            stable.add(i)
        if all(x is not None for x in outcomes) and all((i,k) not in hits for k in range(4)):
            wrong+=1
    margins=[method_margin(records,mode,i) for i in range(6*split,6*split+6)]
    return dict(set_preferences=sum(m>0 for m in margins),correct=len(hits),all_four=len(stable),all_wrong=wrong,greedy=greedy,
                valid=valid,first=first,A=label_a),hits,stable


def gate(tables,candidate):
    comparisons=[]
    for split in SPLITS[1:]:
        for control in ("base-direct","base-neutral"):
            _,old,prior=tables[split,control]
            _,new,current=tables[split,candidate]
            comparisons.append((split,control,len(new-old),len(old-new),len(current)-len(prior)))
    return all(losses==0 and gain>0 for _,_,_,losses,gain in comparisons),comparisons


def audit(build,model,lib,out):
    def read(name):
        return json.loads((out/(name+".json")).read_text())
    plan=read("plan")
    rows=panel()
    check(plan["release"] is False and plan["rows"]==rows and
          plan["cases"]==list(map(list,CASES)) and plan["orders"]==list(map(list,ORDERS)),"plan drift")
    for name,path in (("engine",lib),("model",model),("trainer",build/"slie-fit-down"),
                      ("cli",build/"slie"),("driver",Path(__file__).with_name("membership_labels.py"))):
        check(plan[name]==digest(path),"changed "+name)
    tokens=plan["tokens"]
    prompts=[r["prompt"] for r in rows.values()]
    ids=encode(build/"slie",model,[*prompts,*(p+s for p in prompts for s in (" A"," B"))])
    check(len(tokens)==len(set(tokens))==2 and all(ids[p+s]==ids[p]+[tok] for p in prompts
          for s,tok in zip((" A"," B"),tokens)),"unaligned labels")
    for (_,_,kind),cost in zip(CASES,plan["costs"],strict=True):
        if kind=="lists":
            check(cost=="set invalid","unsupported expected")
        else:
            j=winner(kind)
            check(len(cost)==6 and all(len(c)==2 and 0<2*c[j]<c[1-j]<math.inf for c in cost),
                  "unverified speed label")
    tables={}
    for variant in ("base","candidate"):
        pair=read(variant)
        print(variant,"max score delta",validate_scores(pair,rows,tokens))
        if variant=="base":
            fit=read("fit")
            if plan.get("exploratory"):
                from experiments.membership_balanced import balanced
                check(plan["balanced"]==digest(Path(__file__).with_name("membership_balanced.py"))
                      and plan["source_digest"]==digest(out/"base.json"),"changed exploratory input")
                inputs=balanced(rows),{}
            else:
                inputs=fit_rows(rows,pair[0],tokens)
            body,counts=payload(build/"slie",model,*inputs)
            check(counts==fit["counts"] and hashlib.sha256(body).hexdigest()==fit["input_sha256"],
                  "changed fit inputs")
            verify(out/"candidate.slie",fit["info"],counts)
        for index,split in enumerate(SPLITS):
            for mode in CONTEXT:
                key=split,variant+"-"+mode
                tables[key]=summarize(pair[0],rows,tokens,mode,index)
                print(*key,tables[key][0])
    for name in ("base-lesson","candidate-direct","candidate-lesson"):
        print(name,gate(tables,name))
    return tables


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
