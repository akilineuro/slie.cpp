"""Reserved panels for a matched correction-budget trial."""
from experiments.interval_strategy import BOUNDS,fc,check,q
from experiments.slice_repair_replay import CONTROL
from slie_cpp.interval_checks import verdict

# New descending traversal and fixed overhead tasks. Input order remains lower, upper.
DOMAINS=(
    ("countdown","floor","peak","tick",0),
    ("descent","base","summit","level",0),
    ("unwind","early","late","position",0),
    ("rewind","bottom","top","track",0),
    ("packing","minimum","maximum","parcel",3),
    ("indexing","leftmost","rightmost","record",6),
    ("painting","start","stop","fence post",2),
    ("printing","lo","hi","label",5),
)


def make():
    rows=[]
    for name,x,y,unit,fee in DOMAINS:
        for left,right in BOUNDS:
            if fee:
                desc=(f"Process consecutive {unit} numbers from {x} to {y}. "
                      f"{'Include' if left else 'Exclude'} {x}. {'Include' if right else 'Exclude'} {y}. "
                      f"Return total seconds at one second each plus a fixed {fee} seconds even if empty.")
            else:
                desc=(f"Count down by one from {y} to {x}. "
                      f"{'Count' if right else 'Skip'} the first {unit} and "
                      f"{'count' if left else 'skip'} the last {unit}. Return the number counted.")
            rows.append(((left,right,fee),name,x,y,desc+f" Assume integers {x} < {y}."))
    return rows


HELD=make()


def grid(t):
    (left,right,fee),*_=t
    def total(x,y):
        indices=list(range(x,y+1)) if fee else list(range(y,x-1,-1))
        return fee+sum(1 for i in indices if (i!=x or left) and (i!=y or right))
    cases=[(a,b,total(a,b)) for a in range(-5,0) for b in range(5)]
    probes=[(a,b,b-a-1+left+right+fee) for a in range(3,6) for b in range(9,15-a)]
    check(fc.corroborated_grid(cases,probes),"reserve mismatch")
    return cases


def passed(t,bank):
    return verdict(t[2],t[3],grid(t),bytes.fromhex(bank[q.prompt(t)]["raw"]))=="pass"
