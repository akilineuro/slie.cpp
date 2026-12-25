"""Exhaustively audit visible-example ambiguity in the bounded formula family."""
from collections import defaultdict,Counter
from pathlib import Path
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.formula_search import library,expand,parse
from experiments.formula_trial import VISIBLE
from slie_cpp.formula_checks import verdict


def audit(points):
    buckets = defaultdict(list)
    for expr,n in library():
        raw = (expr+"\n").encode()
        coeff = expand(parse("x","y",raw),"x")
        outputs = tuple(sum(v*x**i*y**j for (i,j),v in coeff.items()) for x,y in points)
        cases = tuple((*p,z) for p,z in zip(points,outputs,strict=True))
        if verdict("x","y",cases,raw)!="pass":
            raise ValueError("numerical and symbolic evaluation disagree")
        buckets[outputs].append((n,expr))
    totals = Counter()
    for rows in buckets.values():
        if len(rows)==1:
            totals["unique"] += 1
        elif rows[0][0]<rows[1][0]:
            totals["extra_correct"] += 1
            totals["false_shortest"] += len(rows)-1
        else:
            totals["tied"] += len(rows)
    return dict(points=points,targets=len(library()),groups=len(buckets),**totals)


if __name__=="__main__":
    print(json.dumps([audit(points) for points in (VISIBLE,((0,0),(1,1)),((3,7),(13,5)))],indent=2))
