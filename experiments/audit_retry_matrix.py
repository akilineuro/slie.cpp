"""Rescore the paired retry matrix, including independent larger-domain checks."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_retry_matrix import (plan,r,q,check,mapping,eligible,classify,
                                            GROUPS,LISTS,CONTROLS,ALL,KEYS,SEEDS)


def check_rules():
    for t in LISTS:
        for n in range(65):
            for k in range(n+1):
                check(mapping(t,n,k)==mapping(t,n,k,True),"inconsistent reference")


def winners(base,pairs):
    # Require exact per-prompt, per-attempt coverage before counting any gains.
    tasks=eligible(base)
    check(len(pairs)==len(SEEDS),"wrong retry budget")
    for pair in pairs:
        r.validate(pair,tasks)
    selected={}
    for t in tasks:
        p=q.prompt(t)
        check(classify(t,base[p],True)=="wrong","invalid initial failure")
        for i,pair in enumerate(pairs,1):
            row=pair[0][p]
            if classify(t,row)=="pass":
                check(classify(t,row,True)=="pass","retry fails larger-domain check")
                selected[p]=i
                break
    return selected


def compare(before,after):
    parts={}
    for name,group in GROUPS.items():
        a={t[0] for t in group if q.prompt(t) in before}
        b={t[0] for t in group if q.prompt(t) in after}
        parts[name]=dict(gained=sorted(b-a),lost=sorted(a-b))
    return parts


def gate(rows):
    return len(rows)==len(r.SEED_SET) and all(
        row["fresh"]["gained"] and row["reserved"]["gained"] and
        not any(s["lost"] for s in row.values()) for row in rows)


def audit(build,model,library,root,out):
    check(r.read(out,"plan")==json.loads(json.dumps(plan(build,model,library,root))),"changed plan")
    check_rules()
    base,repeat=r.read(out,"base")
    restored=r.read(out,"retired")
    r.validate([base,repeat],ALL)
    r.validate([base,restored],ALL)
    previous=r.read(root,"base")[0]
    reused=[t for t in ALL if t not in GROUPS["fresh"]]
    r.validate([{q.prompt(t):bank[q.prompt(t)] for t in reused} for bank in (base,previous)],reused)
    direct={q.prompt(t) for t in LISTS if classify(t,base[q.prompt(t)],True)=="pass"}
    records=[base,repeat,restored]
    print("panels",list(GROUPS),"eligible",len(eligible(base)),"controls",len(CONTROLS))
    def counts(prompts):
        return [sum(q.prompt(t) in prompts for t in group) for group in GROUPS.values()]
    print("direct",counts(direct))
    results={}
    for key in KEYS:
        pairs=r.read(out,key)["pairs"]
        records.extend(bank for pair in pairs for bank in pair)
        selected=winners(base,pairs)
        results[key]=selected
        changes=compare(results["frozen"],selected)
        print(key,counts(direct|selected.keys()),"attempts",list(selected.values()),
              {k:v for k,v in changes.items() if v["gained"] or v["lost"]})
    for arm in r.ARMS:
        print(arm,"gate",gate([compare(results["frozen"],results[f"{arm}-{seed}"])
                                for seed in r.SEED_SET]))
    print("traces",r.audit_answers(build/"slie",model,records))
    return base,results


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
