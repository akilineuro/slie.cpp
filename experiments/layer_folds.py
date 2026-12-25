"""Matched training budgets with the same or different wording on unseen signatures."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.layer_readout import kernel,load_trace,read,exp,validate,ridge,TEST,CLASSES


def folds(rows,sets):
    # Every signature appears in all three families. Keep both name types
    # balanced and keep the same held-out functions across wording conditions.
    keys = list(TEST)
    names = [rows[i]["prompt"].split("(",1)[0] for i in sets[keys[0]][::3]]
    if len(set(names))!=8:
        raise ValueError("expected eight functions")
    for key in keys:
        if [rows[i]["prompt"].split("(",1)[0] for i in sets[key]]!=[n for n in names for _ in range(3)]:
            raise ValueError("unmatched functions")
    for fold in (0,1):
        held = {n for i,n in enumerate(names) if (i//2)%2==fold}
        test = {k:[i for i in sets[k] if rows[i]["prompt"].split("(",1)[0] in held] for k in keys}
        for pair in combinations(keys,2):
            train = [i for k in pair for i in sets[k] if i not in test[k]]+sets["replay"]
            yield fold,pair,train,test


def compare(rows,sets,matrix):
    totals = {k:dict(correct=0,triples=0,examples=0) for k in ("familiar","unseen","control")}
    details = []
    for fold,pair,train,test in folds(rows,sets):
        subsets = dict(test,control=sets["control"])
        scores = ridge.predict(matrix,[r["target"] for r in rows],train,
                               sum(subsets.values(),[]),classes=CLASSES)
        results = {}
        for key,ids in subsets.items():
            result = ridge.metrics(rows,scores,ids)
            bucket = "control" if key=="control" else ("familiar" if key in pair else "unseen")
            totals[bucket]["examples"]+=len(ids)
            for k,v in result.items():
                totals[bucket][k]+=v
            results[key]=result
        details.append(dict(fold=fold,pair=list(pair),results=results))
    return dict(totals=totals,details=details)


def run(source,out,audit):
    data = read(source,"protocol")
    sets = validate(data)
    rows = data["rows"]
    _,features,_=ridge.load(source,data)
    views = load_trace(out/"trace.tsv",rows,features)
    result = {}
    for depth,states in views.items():
        result[depth]={}
        for key,x in states.items():
            entry=compare(rows,sets,kernel(x))
            result[depth][key]=entry
            print(depth,key,[(v["correct"],v["triples"]) for v in entry["totals"].values()],flush=True)
    if audit:
        if read(out,"folds")!=result:
            raise ValueError("fold mismatch")
    else:
        exp.save(out/"folds.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--audit",action="store_true")
    run(**vars(parser.parse_args()))
