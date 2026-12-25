"""Retrospective bounded synthesis baseline. Only visible examples guide search."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.analyze_formula import analyze,expand,parse,verdict,exact,tasks,q,SPLITS,Counter


@lru_cache(maxsize=1)
def library():
    # Smallest representative for every polynomial in this grammar.
    layers = [["x","y","1","2"]]
    seen = set()
    result = {}
    for size in range(4):
        if size:
            layers.append([f"({a}{op}{b})" for n in range(size)
                           for a in layers[n] for b in layers[size-1-n] for op in "+-*"])
        layer = []
        for text in layers[size]:
            coeff = expand(parse("x","y",(text+"\n").encode()),"x")
            key = tuple(sorted((k,v) for k,v in coeff.items() if v))
            if key not in seen:
                seen.add(key)
                result[text] = size
                layer.append(text)
        layers[size] = layer
    return tuple(result.items())


@lru_cache(maxsize=64)
def matches(cases):
    return tuple((expr,n) for expr,n in library()
                 if verdict("x","y",cases,(expr+"\n").encode())=="pass")


def repair(a,b,cases,raw,*,shortest=False):
    if verdict(a,b,cases,raw)!="fail":
        return raw
    options = matches(cases)
    if shortest and options:
        options = tuple(row for row in options if row[1]==options[0][1])
    if len(options)!=1:
        return raw
    candidate = "".join({"x":a,"y":b}.get(k,k) for k in options[0][0])+"\n"
    result = candidate.encode()
    return result if verdict(a,b,cases,result)=="pass" else raw


def run(build,model,out):
    analyze(build,model,out)
    first,_ = json.loads((out/"answers.json").read_text())
    scores = defaultdict(Counter)
    for s,coeff,cases,base,_ in tasks():
        raw = bytes.fromhex(first[q.prompt(base)]["raw"])
        a,b = base[2:4]
        d = exact(a,b,coeff,raw)
        for shortest in (False,True):
            result = repair(a,b,cases,raw,shortest=shortest)
            ok = exact(a,b,coeff,result)
            scores[("shortest_" if shortest else "unique_")+s].update(
                dict(correct=ok,wins=ok and not d,losses=d and not ok,
                     false_switches=result!=raw and not ok,switches=result!=raw))
    return dict(polynomials=len(library()),scores=scores,release=False)


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
