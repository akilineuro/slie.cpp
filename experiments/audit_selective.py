"""Reconstruct per-attempt verdicts from token IDs and compare the policy arms."""
from pathlib import Path
from statistics import median
import json
import sys

from selective_retry import plan,ORDER,PREFIX,check,r,transfer


def decode(ids,pieces):
    check(type(ids) is list and 1<=len(ids)<=32,"length")
    raw = bytearray()
    for j,token in enumerate(ids,1):
        check(type(token) is int and token in pieces,"token")
        stop,piece = pieces[token]
        if not stop:
            raw.extend(piece)
        check((stop or j==32 or b"\n" in raw)==(j==len(ids)),"boundary")
    line,sep,_ = bytes(raw).partition(b"\n")
    return line+sep


def validate(row,mode,lines,states):
    ids = row["ids"]
    check(len(lines)==len(states)==len(ids) and 1<=len(states)<=3,"attempt count")
    expected = 1
    if states[0]=="wrong":
        expected = 2
        if len(states)>1 and states[1]!="pass" and (mode=="full" or
                (len(ids[1])<=15 and ids[0]!=ids[1])):
            expected = 3
    check(len(states)==expected,"retry policy")
    accepted = expected>1 and states[-1]=="pass"
    check(row["accepted"] is accepted and row["line"]==lines[-1 if accepted else 0].hex(),"selection")
    return states[0]=="pass" or accepted


def audit(out,spec):
    check(spec==r.read(out/"plan.json"),"plan drift")
    rules = [transfer.specification(t)[1:] for t in spec["tasks"]]
    for fmt in spec["formats"]:
        records = [r.read(out/f"{fmt}-{j}.json") for j in range(len(ORDER))]
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
              {t for rec in records for row in rec["rows"] for ids in row["ids"] for t in ids})
        memo = {}
        results = []
        def grade(i,line):
            if (i,line) not in memo:
                a,b = [transfer.verify(*spec["tasks"][i][2:4],line,fn,limit=64) for fn in rules[i]]
                check(a==b,"oracle disagreement")
                memo[i,line] = a.status
            return memo[i,line]
        for mode,rec in zip(ORDER,records,strict=True):
            check(rec["mode"]==mode and type(rec["ns"]) is int and rec["ns"]>0,"run")
            success = set()
            before = first = second = work = 0
            for i,(row,n) in enumerate(zip(rec["rows"],spec["lengths"],strict=True)):
                check(type(row["ns"]) is int and 0<row["ns"]<=rec["ns"],"timing")
                lines = [decode(ids,pieces) for ids in row["ids"]]
                states = [grade(i,line) for line in lines]
                if validate(row,mode,lines,states):
                    success.add(i)
                before += int(states[0]=="pass")
                first += int("pass" in states[:2])
                second += int(len(states)==3)
                work += sum(n-PREFIX+len(ids)-1 for ids in row["ids"])
                baseline = records[0]["rows"][i]["ids"]
                check(row["ids"]==baseline[:len(states)],"matched attempt drift")
            check(work==rec["positions"],"work drift")
            results.append((success,dict(parent=before,one=first,final=len(success),
                        pairs=sum(i in success and i+1 in success for i in range(0,64,2)),
                        second=second,work=work)))
        summary = {}
        for mode in ("full","selective"):
            indices = [i for i,v in enumerate(ORDER) if v==mode]
            base = results[indices[0]]
            check(all(results[j]==base for j in indices),"repeat drift")
            times = sorted(x["ns"]/1e6 for j in indices for x in records[j]["rows"])
            summary[mode] = dict(base[1],seconds=[round(records[j]["ns"]/1e9,3) for j in indices],
                                 median_ms=round(median(times),2),p95_ms=round(times[121],2))
        lost = sorted(results[0][0]-results[1][0])
        yield dict(format=fmt,**summary,lost=lost,passed=not lost and
                   summary["selective"]["work"]<summary["full"]["work"])


if __name__=="__main__":
    for summary in audit(Path(sys.argv[1]),plan()[0]):
        print(json.dumps(summary),flush=True)
