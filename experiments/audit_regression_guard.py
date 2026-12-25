"""Reconstruct primary results, including success retention versus both predecessors."""
from dataclasses import asdict
import json
import sys

from regression_guard_transfer import TARGET,PATHS,panel,fit,BASE,previous,r,transfer,check
from slie_cpp import paired_checks,range_checks

ORDER = ("contrast","full","guard")


def groups():
    return dict(transfer=range(128),development=range(128,192),history=range(192,864),
                confirmation=range(864,928),wording=range(928,1056),same=range(1056,1120),
                paraphrase=range(1120,1184))


def evaluate(grades,guard_ids):
    check(set(grades)==set(ORDER) and all(len(v)==1184 and all(x in ("pass","wrong","unsupported")
          for x in v) for v in grades.values()),"incomplete grade map")
    parent,full,guard = [grades[k] for k in ORDER]
    successes = [{i for i,v in enumerate(bank) if v=="pass"} for bank in (parent,full,guard)]
    p,f,g = successes
    old = set(range(1056))
    check((p-f)&old==set(guard_ids) and len(set(guard_ids))==len(guard_ids),"guard coverage")
    summary = {}
    for name,ids in groups().items():
        stats = dict(correct=[len(s.intersection(ids)) for s in successes],
                     gains=sorted((g-p).intersection(ids)),losses=sorted((p-g).intersection(ids)),
                     lost_from_full=sorted((f-g).intersection(ids)))
        if name in ("same","paraphrase"):
            pairs = tuple(zip(ids[::2],ids[1::2],strict=True))
            a,b,c = [{i:v[i] for i in ids} for v in (parent,full,guard)]
            stats["pairs"] = asdict(paired_checks.compare_pairs(pairs,a,c))
            stats["vs_full"] = asdict(paired_checks.compare_pairs(pairs,b,c))
        summary[name] = stats
    lost_gains = sorted(((f-p)-g)&old)
    return dict(panels=summary,previous_gains=len((f-p)&old),lost_gains=lost_gains,
                unrecovered=sorted(set(guard_ids)-g),new_losses=sorted((p-g)-set(guard_ids)),
                passed=not (p-g) and not lost_gains and
                       all(summary[k]["pairs"]["gained"]>0 for k in ("same","paraphrase")))


def load(fmt,name):
    if name=="contrast":
        files = previous.prior(fmt)+[previous.TARGET/name/f"{fmt}-fresh.json"]
    elif name=="full":
        files = [previous.TARGET/name/f"{fmt}-{k}.json" for k in ("transfer","history","confirmation","fresh")]
    else:
        files = [TARGET/name/f"{fmt}-{k}.json" for k in ("transfer","history","confirmation","wording")]
    arrays = [r.read(p) for p in [*files,TARGET/name/f"{fmt}-fresh.json"]]
    check(list(map(len,arrays))==[192,672,64,128,128],"coverage")
    return sum(arrays,[])


def first_change(a,b):
    check(a and b,"empty answer")
    for pos,(x,y) in enumerate(zip(a,b),1):
        if x[0]!=y[0]:
            return pos
    check(len(a)==len(b),"invalid prefix truncation")
    return None


def audit(spec,formats):
    for name,path in PATHS.items():
        check(r.read(TARGET/name/"plan.json")==dict(spec,adapter=r.t.digest(path)),"manifest")
    for a,b in zip(spec["tasks"][1056::2],spec["tasks"][1057::2],strict=True):
        check(a[0]=="head" and b[0]=="drop" and a[1:4]==b[1:4] and
              a[-1].replace("Keep only","Discard").replace("Keep","Remove")==b[-1],"pair")
    old = {x["format"]:x["grades"] for x in map(json.loads,(BASE/"report.jsonl").read_text().splitlines())}
    rules,memo = {},{}
    def grade(t,line):
        key = tuple(t[:4])
        if key not in rules:
            rules[key] = transfer.specification(t)[1:]
        if (key,line) not in memo:
            def status(fn):
                a,b = [fn(*t[2:4],line,rule,limit=64) for rule in rules[key]]
                check(a==b,"verifier disagreement")
                return a.status
            primary = status(transfer.verify)
            memo[key,line] = primary,primary=="unsupported" and status(range_checks.verify)=="pass"
        return memo[key,line]
    for fmt in formats:
        check(fmt in spec["formats"],"precision")
        banks = {name:load(fmt,name) for name in ORDER}
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
            {x[0] for bank in banks.values() for row in bank for x in row})
        grades,extra = {},{}
        for name,bank in banks.items():
            labels = [grade(t,transfer.line(row,pieces,n)) for row,t,n in
                      zip(bank,spec["tasks"],spec["lengths"],strict=True)]
            grades[name] = [v for v,_ in labels]
            extra[name] = [i for i,(_,added) in enumerate(labels) if added]
            if name!="guard":
                check(grades[name][:1056]==old[fmt][name],"prior verdicts")
        guards = spec["guards"][fmt]
        result = evaluate(grades,[i for i,_ in guards])
        check(all(first_change(banks["contrast"][i],banks["full"][i])==j for i,j in guards),"first failure")
        def positions(a,ids):
            return {i:first_change(banks[a][i],banks["guard"][i]) for i in ids}
        result.update(targeted=positions("contrast",[i for i,_ in guards]),
                      replay=positions("contrast",spec["groups"][fmt]),
                      failures=positions("contrast",result["new_losses"]),
                      forgotten=positions("full",result["lost_gains"]))
        yield dict(format=fmt,results=result,grades=grades,extra=extra)


if __name__=="__main__":
    fit.run(False)
    spec = panel()
    for row in audit(spec,sys.argv[1:] or spec["formats"]):
        print(json.dumps(row),flush=True)
