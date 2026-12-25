"""Rebuild answer bytes, verify request pairing and measure use of length hints."""
from collections import Counter
import json
import subprocess

from experiments import range_length as t,range_count as extra
from experiments.audit_ranges import check_answer

LISTS=("plain","computed","given","offset","using_bare")
COUNTS=("count","seven","bare","subtract","equation")


def pieces(model,ids):
    ids=sorted(ids)
    if not ids or any(type(i) is not int or i<0 for i in ids):
        raise ValueError("invalid generated ID")
    lines=subprocess.check_output(["build/slie","token-pieces",model,*map(str,ids)]).decode().splitlines()
    output={}
    for token,line in zip(ids,lines,strict=True):
        i,stop,data=line.split("\t")
        if int(i)!=token or stop not in ("0","1"):
            raise ValueError("bad piece")
        output[token]=(stop=="1",bytes.fromhex(data))
    return output


def validate(row,table,expected,limit,cached):
    tokens=row["tokens"]
    if (row["prompt"]!=expected or row["cached"]!=cached or not 1<=len(tokens)<=limit
            or any(type(i) is not int or i not in table for i in tokens)):
        raise ValueError("invalid prompt, route or token sequence")
    terminal=table[tokens[-1]][0]
    if (any(table[i][0] for i in tokens[:-1]) or (not terminal and len(tokens)!=limit)
            or row["finish"]!=("stop" if terminal else "length")):
        raise ValueError("invalid stop or length")
    if b"".join(table[i][1] for i in tokens if not table[i][0])!=row["text"].encode():
        raise ValueError("output differs from token pieces")


def load(a,spec,b,follow):
    root=(a.count if follow else a.out)/b
    arms=extra.ARMS if follow else t.ARMS
    names=[f"{name}-{arm}.json" for name in t.MODELS for arm in arms]
    if (t.read(root/"protocol.json")!=dict(spec,arms=list(arms)) or
            t.read(root/"manifest.json")!={f:t.fingerprint(root/f) for f in ["protocol.json",*names]}):
        raise ValueError("changed files or protocol")
    data={f:t.read(root/f) for f in names}
    table=pieces(a.model,{i for rows in data.values() for row in rows for i in row["tokens"]})
    render=extra.question if follow else t.question
    result={}
    for name in t.MODELS:
        by_arm={arm:data[f"{name}-{arm}.json"] for arm in arms}
        for arm,rows in by_arm.items():
            for k,(case,row) in enumerate(zip(t.CASES,rows,strict=True)):
                source=by_arm["bare" if follow else "count"][k]
                validate(row,table,render(case,arm,source),spec["list_limit" if arm in LISTS else "count_limit"],
                         64 if arm in LISTS else 0)
        result[name]=by_arm
    return result


def judged(row,i,n):
    if row["finish"]!="stop":
        return False,None
    ok=check_answer(row,i,n)
    if ok!=t.r.correct(i,row["text"],n):
        raise ValueError("verifiers disagree")
    try:
        values=json.loads(row["text"])
    except (ValueError,RecursionError):
        return False,None
    if type(values) is not list or any(type(v) is not int for v in values):
        return False,None
    return ok,len(values)


def summarize(data):
    counts={arm:[t.count_value(r) for r in data[arm]] for arm in COUNTS}
    scalars={}
    for arm,values in counts.items():
        scalars[arm]=dict(correct=sum(v==n for v,(_,n) in zip(values,t.CASES,strict=True)),
                          responses=dict(Counter(map(str,values))),
                          truncated=sum(r["finish"]=="length" for r in data[arm]))
    success={}
    sizes={}
    for arm in LISTS:
        observed=[judged(r,i,n) for r,(i,n) in zip(data[arm],t.CASES,strict=True)]
        success[arm]={c for c,(ok,_) in zip(t.CASES,observed) if ok}
        sizes[arm]=[size for _,size in observed]
    groups={}
    for arm,cases in success.items():
        group=dict(correct=len(cases),by_length={n:sum(c[1]==n for c in cases) for n in t.LENGTHS},
                   right_size=sum(size==n for size,(_,n) in zip(sizes[arm],t.CASES)),
                   gained=sorted(cases-success["plain"]),lost=sorted(success["plain"]-cases))
        if arm!="plain":
            supplied=(counts["count"] if arm=="computed" else counts["bare"] if arm=="using_bare" else
                      [n+int(arm=="offset") for _,n in t.CASES])
            group["followed_wrong"]=sum(h is not None and h!=n and size==h
                                          for h,size,(_,n) in zip(supplied,sizes[arm],t.CASES))
        groups[arm]=group
    # Offline replay of a stop-on-first-verified-answer policy. Count all
    # generated positions, including failed attempts and any scalar call.
    replay={}
    for arm,source in (("using_bare","bare"),("given",None)):
        tokens=sum(len(r["tokens"]) for r in data["plain"])
        retries=0
        for k,c in enumerate(t.CASES):
            if c in success["plain"]:
                continue
            retries+=1
            tokens+=len(data[arm][k]["tokens"])
            if source:
                tokens+=len(data[source][k]["tokens"])
        replay[arm]=dict(retries=retries,accepted=len(success["plain"]|success[arm]),tokens=tokens)
    return dict(counts=scalars,lists=groups,replay=replay)


def audit(a,spec):
    reports={}
    for b in t.BACKENDS:
        first=load(a,spec,b,False)
        second=load(a,spec,b,True)
        reports[b]={name:summarize({**first[name],**second[name]}) for name in t.MODELS}
    return reports
