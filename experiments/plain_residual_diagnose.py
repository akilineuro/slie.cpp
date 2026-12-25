"""Locate first divergences and later errors hidden by wrong generated prefixes."""
import csv
import json
import math

from plain_residual_fit import ROOT, SOURCE, PARENT, build, validate, check, r


def diagnose(rows,records,bank):
    check(len(rows)==len(records) and len(bank)==16,"coverage")
    seen = set()
    failures = []
    targets = []
    for index,((i,j,trained,v),rec) in enumerate(zip(rows,records,strict=True)):
        predicted,rank = int(rec["predicted"]),int(rec["rank"])
        margin = float(rec["margin"])
        check(int(rec["row"])==index and int(rec["position"])==v[0]+j and
              int(rec["target"])==v[-2] and int(rec["reference"])==v[-1] and
              math.isfinite(margin) and rank>=1 and (rank==1)==(predicted==v[-2]) and
              (margin==0 or (margin>0)==(rank==1)),"token scores")
        prefix = [t[0] for t in bank[i]]
        reached = prefix[:j]==v[v[0]+1:-2]
        check((i not in seen)==reached and (not reached or
              (len(prefix)>j and prefix[j]==predicted)),"trace disagreement")
        if trained:
            targets.append(dict(answer=i,position=j,rank=rank,margin=margin,reached=reached))
        if rank!=1:
            check(trained,"protected token lost")
            failures.append([i,j])
            seen.add(i)
    return dict(targets=targets,failures=failures,direct_errors=len(seen))


def review():
    plan,_,rows = build()
    info = validate(plan)
    result = {}
    for name,folder in (("parent",SOURCE),("child",ROOT)):
        digest = info["parent_id" if name=="parent" else "adapter_id"]
        bank = r.read(folder/"answers.json")["bank"][:16]
        with (ROOT/"scores.tsv").open() as f:
            records = [row for row in csv.DictReader(f,delimiter="\t") if row["adapter"]==digest]
        result[name] = diagnose(rows,records,bank)
    return result


if __name__=="__main__":
    print(json.dumps(review()))
