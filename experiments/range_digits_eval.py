"""Compare complete answers and observed digit decisions for two matched refits."""
from collections import Counter

from experiments.range_continuation_eval import answer,exposure
from experiments.range_decisions import DIGITS
from experiments.range_early_eval import compare,drift,digit_risk
from experiments.range_retention import read,results


def outcomes(parent,previous,child,points):
    """Keep changes before a guarded position separate from losses at that digit."""
    counts=Counter()
    rescued=set()
    for c,k in sorted(points):
        text=answer(c)
        if not 0<k<len(text) or not text[k-1:k+1].isdigit():
            raise ValueError("not an intermediate digit")
        want=DIGITS[int(text[k])]
        if exposure(c,k,parent[c])!=want:
            raise ValueError("unverified digit")
        def state(rows):
            token=exposure(c,k,rows[c])
            if token is None:
                return "unreached"
            if token==want:
                return "kept"
            return "closed" if token==60 else "other"
        before,after=state(previous),state(child)
        counts[before+"/"+after]+=1
        if before=="closed" and after=="kept":
            rescued.add(c)
    return dict(transitions=dict(counts),rescued=sorted(rescued),
                completed=sorted(c for c in rescued if child[c]["ok"]))


def audit(a,spec,b):
    from experiments.range_endpoint_eval import parent_record
    parent,previous,child={},{},{}
    for i,(cases,_) in enumerate(spec["history"]):
        label="child" if i==len(spec["history"])-1 else f"history{i}"
        for dest,path in ((parent,parent_record(a,spec,b,i)),(previous,a.ninth/f"{b}-{label}.json"),
                          (child,a.dest/f"{b}-history{i}.json")):
            rows=read(path)
            results(rows,cases)
            dest.update(zip(cases,rows,strict=True))
    digits=set(spec["digits"])
    original={(tuple(c),k) for c,k in read(a.ninth/"protocol.json")["guards"]}
    if digits&original or set(spec["guards"])!=digits|original:
        raise ValueError("changed original replay")
    report=compare(previous,child,set(),set(spec["required"][b]),set(spec["guards"]),
                   set(spec["disagreements"]))
    # Trial nine also lost answers by continuing too long. Its failures are not
    # exclusively early closes, so use first-error-independent retention counts.
    del report["recovery"]
    report["digits"]=outcomes(parent,previous,child,digits)
    report["new_cuts"]=digit_risk(parent,previous,child)
    report["original"]=drift(parent,child,original)
    report["added"]=drift(parent,child,digits)
    report["prior_losses"]=sorted(c for c in spec["required"][b] if not previous[c]["ok"])
    report["restored"]=sorted(c for c in report["prior_losses"] if child[c]["ok"])
    report["fresh_errors"]={}
    for arm in ("base","parent","child"):
        rows=read(a.dest/f"{b}-{arm}.json")
        offset=0
        groups={}
        for key,cases in spec["fresh"].items():
            groups[key]=fresh_failures(cases,rows[offset:offset+len(cases)])
            offset+=len(cases)
        if offset!=len(rows):
            raise ValueError("unexpected extra generation")
        report["fresh_errors"][arm]=groups
    return report


def fresh_failures(cases,rows):
    """Locate the first wrong value or stop relative to the expected list."""
    results(rows,cases)
    counts=Counter()
    for c,row in zip(cases,rows,strict=True):
        text=row["text"]
        expected=answer(c)
        if row["ok"]:
            label="correct"
        elif row["finish"]=="length":
            label="truncated"
        else:
            k=next((i for i,(a,b) in enumerate(zip(expected,text)) if a!=b),
                   min(len(expected),len(text)))
            pair=(expected[k:k+1],text[k:k+1])
            if pair==(",","]"):
                label="early_close"
            elif pair==("]",","):
                label="continued"
            elif pair[0].isdigit() and pair[1]=="]":
                label="cut_number" if k and expected[k-1].isdigit() else "missing_value"
            elif pair[0].isdigit() and pair[1].isdigit():
                label="later_value" if "," in expected[:k] else "first_value"
            else:
                label="other"
        counts[label]+=1
    return dict(counts)
