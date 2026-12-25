"""Reconstruct request choices from token IDs and independent serial checks."""
import json
from pathlib import Path
from statistics import median
import sys

import bounds_live as live
import bounds_reuse as reuse
from audit_selective import decode
from bounds_live import r,check,transfer,slice_bounds,PREFIX


def validate(row,mode,n,lines,states,edit):
    retry = mode!="edit" and states[0]=="wrong" and edit is None
    count = 1+int(retry)
    check(len(row["ids"])==len(lines)==len(states)==count,"retry policy")
    accepted = retry and states[-1]=="pass"
    check(row["edited"] is (edit is not None) and row["accepted"] is accepted,"decision")
    selected = edit if edit is not None else lines[-1 if accepted else 0]
    check(selected.hex()==row["line"],"wrong selection")
    expected = [PREFIX]+([n-1 if mode=="reuse" else PREFIX] if retry else [])
    check(row["lengths"]==[n]*count and row["cache"]==expected,"retention")
    work = sum(n-keep+len(tokens)-1 for tokens,keep in zip(row["ids"],expected,strict=True))
    return work,states[0]=="pass" or edit is not None or accepted


def score(data,spec,pieces,rules,memo):
    mode = data["mode"]
    passed = set()
    work = attempts = direct = unsupported = edits = accepted = 0
    for i,(row,task,n,rule) in enumerate(zip(data["rows"],spec["tasks"],spec["lengths"],rules,strict=True)):
        check(type(row["ns"]) is int and 0<row["ns"]<=data["ns"],"duration")
        lines = [decode(ids,pieces) for ids in row["ids"]]
        states = []
        for line in lines:
            key = tuple(task[:4]),line
            if key not in memo:
                a,b = [transfer.verify(*task[2:4],line,fn,limit=64) for fn in rule[1:]]
                check(a==b,"disagreement")
                edit = slice_bounds.exchange(*task[2:4],line,*rule[1:])
                check(edit is None or (a.status=="wrong" and edit==rule[0]),"unverified edit")
                memo[key] = a.status,edit
            states.append(memo[key][0])
        edit = memo[tuple(task[:4]),lines[0]][1]
        cost,ok = validate(row,mode,n,lines,states,edit)
        work += cost
        edits += int(edit is not None)
        attempts += len(lines)-1
        direct += states[0]=="pass"
        unsupported += states[0]=="unsupported"
        accepted += row["accepted"]
        if ok:
            passed.add(i)
    check(work==data["positions"],"processed positions")
    if mode in reuse.ORDER:
        check(data["calls"]==attempts and data["successes"]==(attempts if mode=="reuse" else 0),"rewinds")
    high = data["high"]
    check(PREFIX<=high["resident"]<=high["reserved"]<=data["capacity"]==3072 and
          high["active"]==8 and high["queued"]<=8,"pool counters")
    return passed,dict(raw=direct,unsupported=unsupported,edits=edits,attempts=attempts,
                       accepted=accepted,final=len(passed),work=work,
                       pairs=sum(i in passed and i+1 in passed for i in range(0,64,2)))


def audit(out,spec):
    check(r.read(out/"plan.json")==spec,"manifest drift")
    for a,b in zip(spec["tasks"][::2],spec["tasks"][1::2],strict=True):
        check(a[0]=="head" and b[0]=="drop" and a[1:4]==b[1:4] and
              a[-1].replace("Keep","Remove")==b[-1],"pair")
    rules = [transfer.specification(t) for t in spec["tasks"]]
    memo = {}
    for fmt in spec["formats"]:
        data = [r.read(out/f"{fmt}-{j}.json") for j in range(4)]
        modes = spec["order"]
        check([d["mode"] for d in data]==modes,"order")
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                    {t for d in data for row in d["rows"] for ids in row["ids"] for t in ids})
        scores = [score(d,spec,pieces,rules,memo) for d in data]
        result = dict(format=fmt)
        for j in (0,1):
            k = 3-j
            check(scores[j]==scores[k],"repeat score drift")
            check(all(a["ids"]==b["ids"] and a["line"]==b["line"] for a,b in
                      zip(data[j]["rows"],data[k]["rows"],strict=True)),"repeat output drift")
            times = sorted(row["ns"]/1e6 for q in (j,k) for row in data[q]["rows"])
            result[modes[j]] = dict(scores[j][1],median_ms=round(median(times),2),p95_ms=round(times[121],2),
                seconds=[round(data[q]["ns"]/1e9,3) for q in (j,k)],
                private=max(data[q]["high"]["resident"]-PREFIX for q in (j,k)),
                reserved=max(data[q]["high"]["reserved"]-PREFIX for q in (j,k)),
                bytes_per_token=data[j]["bytes_per_token"])
        pairs = list(zip(data[0]["rows"],data[1]["rows"],strict=True))
        result["initial_drift"] = [i for i,(a,b) in enumerate(pairs) if a["ids"][0]!=b["ids"][0]]
        result["lost"] = sorted(scores[0][0]-scores[1][0])
        if modes[0]=="fresh":
            result["token_drift"] = [i for i,(a,b) in enumerate(pairs) if a["ids"]!=b["ids"]]
            result["selection_drift"] = [i for i,(a,b) in enumerate(pairs) if a["line"]!=b["line"]]
            result["passed"] = not result["token_drift"] and not result["selection_drift"] and scores[0][1]["work"]>scores[1][1]["work"]
        else:
            result["passed"] = not result["initial_drift"] and not result["lost"] and scores[1][1]["pairs"]>scores[0][1]["pairs"]
        yield result


if __name__=="__main__":
    out = Path(sys.argv[1])
    spec = (live if r.read(out/"plan.json")["order"]==list(live.ORDER) else reuse).plan()
    for result in audit(out,spec):
        print(json.dumps(result),flush=True)
