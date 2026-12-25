"""Check lineage, trace agreement and vocabulary rank constraints for the fixed panel."""
import csv
import json
import math
from token_gaps import ROOT,CONFIGS,PATHS,r,prepare,check


def parse(rows,cases,names):
    scores = {}
    for d in rows:
        i = int(d["row"])
        check(0<=i<len(cases) and d["adapter"] in names,"identity")
        case = cases[i]
        key = i,names[d["adapter"]]
        check(key not in scores and int(d["position"])==case["prompt"]+len(case["history"]),"position")
        rec = {k:int(d[k]) for k in ("target","reference","predicted","rank","rival")}
        rec.update({k:float(d[k]) for k in ("margin","reference_gap","nll")})
        a,b,winner,rank,other = (rec[k] for k in ("target","reference","predicted","rank","rival"))
        margin,gap,nll = (rec[k] for k in ("margin","reference_gap","nll"))
        check((a,b)==(case["target"],case["reference"]) and a!=b and a!=other and
              1<=rank<=151936 and all(0<=t<151936 for t in (a,b,winner,other)),"labels")
        check(all(map(math.isfinite,(margin,gap,nll))) and nll>=0 and margin<=gap and
              (other!=b or gap==margin) and nll+1e-9>=max(0,-margin),"scores")
        check((rank==1)==(winner==a) and (winner==a or winner==other) and
              (winner==a)==(margin>0 or (margin==0 and a<other)),"winner")
        scores[key] = rec
    check(len(scores)==len(names)*len(cases),"coverage")
    return scores


def report():
    spec,_ = prepare()
    check(spec==r.read(ROOT/"plan.json"),"frozen inputs")
    cases = spec["cases"]
    names = {"base":"base",**{p.read_bytes()[-32:].hex():k for k,p in PATHS.items()}}
    check(len(names)==3,"lineage")
    results = [dict(case=x,scores={}) for x in cases]
    for config in CONFIGS:
        with (ROOT/f"{config}.tsv").open() as f:
            scores = parse(csv.DictReader(f,delimiter="\t"),cases,names)
        for i,case in enumerate(cases):
            bank = {k:scores[i,k] for k in names.values()}
            if config=="metal-"+case["fmt"]:
                check(all(bank[k]["predicted"]==case[k] for k in PATHS),"trace mismatch")
            results[i]["scores"][config] = bank
    return results


if __name__=="__main__":
    print(json.dumps(report()))
