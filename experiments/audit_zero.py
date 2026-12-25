"""Reconstruct direct-answer grades, matched pairs, retention and errors by operation."""
from dataclasses import asdict
import json
import sys

from zero_transfer import fit,BASE,DEST,OUT,ARMS,PATHS,panel,check,r,transfer
from slie_cpp import paired_checks,range_checks

OLD = 1312
TOTAL = OLD+128


def pair_report(a,b,pairs):
    ids = sum((list(p) for p in pairs),[])
    return asdict(paired_checks.compare_pairs(tuple(map(tuple,pairs)),*[{i:bank[i] for i in ids} for bank in (a,b)]))


def evaluate(fmt,a,b,original,added,pairs):
    check(fmt in ("fp32","int8","int4") and len(pairs)==8 and
          all(0<=i<OLD for p in pairs for i in p),"panel")
    for bank,extra in ((a,original),(b,added)):
        check(len(bank)==TOTAL and set(bank)<={"pass","wrong","unsupported"} and
              len(set(extra))==len(extra) and all(0<=i<TOTAL and bank[i]=="unsupported" for i in extra),"grades")
    changes = transfer.changes(a,b)
    extra_losses = [i for i in original if b[i]!="pass" and i not in added]
    training = pair_report(a,b,pairs)
    solved = [sum(b[p[k]]=="pass" for p in pairs) for k in (0,1)]
    fresh = {}
    for label,lo in (("original",OLD),("paraphrase",OLD+64)):
        ids = range(lo,lo+64)
        fresh[label] = pair_report(a,b,list(zip(ids[::2],ids[1::2],strict=True)))
    return dict(overall=changes,training=training,solved=solved,extra_losses=extra_losses,fresh=fresh,
                passed=not changes["losses"] and not extra_losses and
                       (fmt!="int4" or training["after"]==8) and all(x["gained"]>0 for x in fresh.values()))


def audit(fresh_only=False):
    spec = panel()
    plan = r.read(OUT/"plan.json")
    for arm,path in PATHS.items():
        check(r.read(DEST/arm/"plan.json")==dict(spec,adapter=r.t.digest(path)),"manifest")
        if arm in ARMS:
            fit.validate(plan,arm)
    for a,b in zip(spec["tasks"][OLD::2],spec["tasks"][OLD+1::2],strict=True):
        check(a[0]=="head" and b[0]=="drop" and a[1:4]==b[1:4] and
              a[-1].replace("Keep","Remove").replace("Retain","Discard")==b[-1],"pair")
    old = list(map(json.loads,(BASE/"report.jsonl").read_text().splitlines()))
    rules,memo = {},{}
    def grade(t,line):
        key = tuple(t[:4])
        if key not in rules:
            rules[key] = transfer.specification(t)[1:]
        if (key,line) not in memo:
            def status(fn):
                a,b = [fn(*t[2:4],line,rule,limit=64) for rule in rules[key]]
                check(a==b,"specifications")
                return a.status
            primary = status(transfer.verify)
            memo[key,line] = primary,primary=="unsupported" and status(range_checks.verify)=="pass"
        return memo[key,line]
    lo = OLD if fresh_only else 0
    for fmt,control in zip(spec["formats"],old,strict=True):
        check(fmt==control["format"],"format")
        banks = {}
        for name in PATHS:
            rows = r.read(DEST/name/f"{fmt}-fresh.json")
            check(len(rows)==128,"fresh count")
            if not fresh_only:
                rows = r.read(BASE/f"{fmt}.json" if name=="parent" else DEST/name/f"{fmt}-history.json")+rows
            banks[name] = rows
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for bank in banks.values() for row in bank for x in row})
        grades,extra = {},{}
        for name,bank in banks.items():
            labels = [grade(t,transfer.line(row,pieces,n)) for row,t,n in
                      zip(bank,spec["tasks"][lo:],spec["lengths"][lo:],strict=True)]
            grades[name] = [v for v,_ in labels]
            extra[name] = [i for i,(_,added) in enumerate(labels,lo) if added]
        if fresh_only:
            yield dict(format=fmt,grades=grades,extra=extra)
            continue
        check(grades["parent"][:OLD]==control["grades"]["child"] and
              [i for i in extra["parent"] if i<OLD]==control["extra"]["child"],"baseline")
        results = {}
        for arm in ARMS:
            stats = evaluate(fmt,grades["parent"],grades[arm],extra["parent"],extra[arm],spec["pairs"])
            stats["replay_changes"] = [i for i in plan["protected"][fmt] if banks[arm][i]!=banks["parent"][i]]
            stats["by_mode"] = {}
            for mode in ("head","drop","clip","tail"):
                ids = [i for i,t in enumerate(spec["tasks"]) if t[0]==mode]
                stats["by_mode"][mode] = [sum(i in ids for i in stats["overall"][k]) for k in ("gains","losses")]
            results[arm] = stats
        yield dict(format=fmt,grades=grades,extra=extra,results=results)


if __name__=="__main__":
    for row in audit(sys.argv[1:]==["fresh"]):
        print(json.dumps(row),flush=True)
