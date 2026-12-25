"""Inspect watched scores at the first change under identical token history."""
from collections import Counter
import math
from experiments.range_trace import WATCH

DIGITS = tuple(range(15,25))
STOP = (151643,151645)
TEXT = dict(zip(WATCH,("[",",","]"," ",*map(str,range(10))),strict=True))


def validate(row,limit):
    trace = row["trace"]
    if not 1<=len(trace)<=limit or (row["finish"]=="length" and len(trace)!=limit):
        raise ValueError("invalid trace length")
    text = []
    for j,(token,scores) in enumerate(trace):
        if len(scores)!=len(WATCH) or not all(map(math.isfinite,scores)):
            raise ValueError("bad score vector")
        if token in STOP:
            if row["finish"]!="stop" or j!=len(trace)-1:
                raise ValueError("out-of-place stop")
        elif token in WATCH:
            if scores[WATCH.index(token)]!=max(scores):
                raise ValueError("greedy selection disagrees with score trace")
            text.append(TEXT[token])
        else:
            raise ValueError(f"unrecognized list token {token}")
    if (trace[-1][0] in STOP)!=(row["finish"]=="stop") or "".join(text)!=row["text"]:
        raise ValueError("trace does not reconstruct answer")


def fork(parent,child):
    for j,((old,before),(new,after)) in enumerate(zip(parent,child)):
        if old==new:
            continue
        if old not in WATCH or new not in WATCH:
            return dict(position=j,old=old,new=new,decision="unwatched")
        a,b = WATCH.index(old),WATCH.index(new)
        if old in DIGITS and new in DIGITS:
            decision = "opening" if not any(x[0]==11 for x in parent[:j]) else "later_digit"
        elif (old,new)==(11,60):
            decision = "earlier_close"
        elif (old,new)==(60,11):
            decision = "later_close"
        else:
            decision = "other"
        return dict(position=j,old=old,new=new,decision=decision,
                    old_lead=before[a]-before[b],new_lead=after[b]-after[a],
                    old_change=after[a]-before[a],new_change=after[b]-before[b])
    if len(parent)!=len(child):
        raise ValueError("missing terminal event")
    return None


def transitions(parent,child):
    counts = Counter()
    changes = []
    for p,c in zip(parent,child,strict=True):
        diff = fork(p["trace"],c["trace"])
        if not diff:
            if p["ok"]!=c["ok"]:
                raise ValueError("changed correctness with identical tokens")
            continue
        effect = "gain" if c["ok"] and not p["ok"] else "loss" if p["ok"] and not c["ok"] else "tie"
        counts[effect+"/"+diff["decision"]] += 1
        changes.append(dict(start=c["start"],length=c["length"],effect=effect,**diff))
    return dict(counts=dict(counts),decisions=changes)
