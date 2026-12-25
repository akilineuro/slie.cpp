"""Rebuild the full-line fit and compare all raw generations without any repair."""
from contextlib import redirect_stdout
from dataclasses import asdict
import json
from pathlib import Path
import sys

from full_line_transfer import TARGET,setup,fit,r,check,transfer,PATHS,paired_checks,range_checks,prior


def groups(spec):
    selected = [128+i for i in spec["selected"]]
    opposite = [i^1 for i in selected]
    check(len(set(selected+opposite))==46 and all(128<=i<192 for i in selected),"indices")
    return dict(training=selected,opposite=opposite,development=range(128,192),
                earlier_transfer=range(128),history=range(192,864),confirmation=range(864,928),
                same=range(928,992),reworded=range(992,1056))


def compare(spec,before,after):
    check(len(before)==len(after)==1056,"answer count")
    out = {}
    for name,ids in groups(spec).items():
        a,b = [{i:bank[i] for i in ids} for bank in (before,after)]
        stats = transfer.changes(list(a.values()),list(b.values()))
        for key in ("gains","losses"):
            stats[key] = [ids[i] for i in stats[key]]
        if name not in ("training","opposite","history"):
            paired = tuple(zip(ids[::2],ids[1::2],strict=True))
            stats["pairs"] = asdict(paired_checks.compare_pairs(paired,a,b))
        out[name] = stats
    out["passed"] = (all(out[g]["pairs"]["gained"]>0 for g in ("same","reworded"))
                     and not any(a=="pass" and b!="pass" for a,b in zip(before,after)))
    return out


def audit(spec,formats):
    for name,path in PATHS.items():
        check(r.read(TARGET/name/"plan.json")==dict(spec,adapter=r.t.digest(path)),"manifest drift")
    reference = {x["format"]:x["grades"]["contrast"] for x in
                 map(json.loads,Path("runs/opening-guard-01/report.jsonl").read_text().splitlines())}
    rules,memo = {},{}
    for k,ids in groups(spec).items():
        if k not in ("training","opposite","history"):
            for i,j in zip(ids[::2],ids[1::2],strict=True):
                a,b = [spec["tasks"][n] for n in (i,j)]
                check(a[0]=="head" and b[0]=="drop" and a[1:4]==b[1:4] and
                      a[-1].replace("Keep","Remove").replace("Retain","Skip")==b[-1],"opposites")
    def grade(t,line):
        key = tuple(t[:4])
        if key not in rules:
            rules[key] = transfer.specification(t)[1:]
        if (key,line) not in memo:
            def assess(fn):
                a,b = [fn(*t[2:4],line,rule,limit=64) for rule in rules[key]]
                check(a==b,"rule mismatch")
                return a.status
            status = assess(transfer.verify)
            extra = status=="unsupported" and assess(range_checks.verify)=="pass"
            memo[key,line] = status,extra
        return memo[key,line]
    for fmt in formats:
        check(fmt in spec["formats"],"format")
        banks = {}
        for name in PATHS:
            files = prior(fmt) if name=="contrast" else [TARGET/name/f"{fmt}-{k}.json" for k in
                                                        ("transfer","history","confirmation")]
            rows = [r.read(p) for p in [*files,TARGET/name/f"{fmt}-fresh.json"]]
            check(list(map(len,rows))==[192,672,64,128],"panel lengths")
            banks[name] = sum(rows,[])
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                   {x[0] for bank in banks.values() for row in bank for x in row})
        grades,extras = {},{}
        for name,bank in banks.items():
            labels = [grade(t,transfer.line(row,pieces,n)) for row,t,n in
                      zip(bank,spec["tasks"],spec["lengths"],strict=True)]
            grades[name] = [x[0] for x in labels]
            extras[name] = [i for i,x in enumerate(labels) if x[1]]
        check(grades["contrast"][:928]==reference[fmt],"prior grades")
        moves,losses = {},[]
        for i in spec["groups"][fmt]:
            check(grades["contrast"][i]=="pass","unverified replay")
            a,b = [[x[0] for x in banks[k][i]] for k in PATHS]
            if a!=b:
                moves[i] = next(j for j,(u,v) in enumerate(zip(a,b),1) if u!=v)
            if grades["full"][i]!="pass":
                losses.append(i)
        result = compare(spec,grades["contrast"],grades["full"])
        yield dict(format=fmt,results=result,changes=moves,replay_losses=losses,
                   grades=grades,extra=extras)


if __name__=="__main__":
    with redirect_stdout(sys.stderr):
        fit.run(False)
    spec = setup()
    for row in audit(spec,sys.argv[1:] or spec["formats"]):
        print(json.dumps(row),flush=True)
