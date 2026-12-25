"""Locate the earliest changed token and shared failures for verification-only panels."""
from collections import Counter
from pathlib import Path
import json

from full_line_transfer import TARGET,OUT,prior,r,check,transfer
from slie_cpp.slice_diagnostics import diagnose


def delta(a,b):
    return ({i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!="pass" and y=="pass"},
            {i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x=="pass" and y!="pass"})


def review():
    rows = list(map(json.loads,(OUT/"report.jsonl").read_text().splitlines()))
    spec = r.read(TARGET/"full"/"plan.json")
    check([d["format"] for d in rows]==spec["formats"],"formats")
    results = {}
    for d in rows:
        fmt = d["format"]
        parent = sum([r.read(path) for path in prior(fmt)],[])+r.read(TARGET/"contrast"/f"{fmt}-fresh.json")
        child = sum([r.read(TARGET/"full"/f"{fmt}-{k}.json") for k in
                     ("transfer","history","confirmation","fresh")],[])
        a,b = d["grades"]["contrast"],d["grades"]["full"]
        check(len(a)==len(parent)==len(child)==1056,"attempt count")
        gained,lost = delta(a,b)
        replay = set(spec["groups"][fmt])
        check(not gained.intersection(replay) and sorted(lost.intersection(replay))==sorted(d["replay_losses"]),"guards")
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                     {x[0] for bank in (parent,child) for i in gained|lost for x in bank[i]})
        def change(i):
            task = spec["tasks"][i]
            ids = [[x[0] for x in bank[i]] for bank in (parent,child)]
            pos = next(j for j,(x,y) in enumerate(zip(*ids),1) if x!=y)
            labels = []
            for bank,expected in ((parent,a[i]),(child,b[i])):
                line = transfer.line(bank[i],pieces,spec["lengths"][i])
                label = diagnose(*task[:4],line)
                check(expected==(label if label in ("pass","unsupported") else "wrong"),"diagnosis")
                labels.append(label)
            return [i,pos,*labels]
        gains = [change(i) for i in sorted(gained)]
        losses = [change(i) for i in sorted(lost)]
        results[fmt] = dict(gains=gains,losses=losses,loss_positions=Counter(x[1] for x in losses),
                            lost_to=Counter(x[3] for x in losses))
    for field in ("gains","losses"):
        results["common_"+field] = sorted(set.intersection(
            *({x[0] for x in results[fmt][field]} for fmt in spec["formats"])))
    return results


if __name__=="__main__":
    print(json.dumps(review()))
