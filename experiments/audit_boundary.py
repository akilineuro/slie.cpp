"""Independent trace audit, retention, paired behavior and supplementary grammar review."""
from dataclasses import asdict
from pathlib import Path
import json
import sys

from boundary_transfer import GROUPS,WORDING,fit,prior,check,r,setup,transfer,paired_checks
from slie_cpp import range_checks


def groups(protected):
    result = {name:list(range(lo,hi)) for name,(lo,hi) in GROUPS.items()}
    result["fit"] = [80+i for i in fit.TRAIN]
    result["other"] = [80+i for i in range(64) if i not in fit.TRAIN]
    result["history"] = list(range(144,672))
    result["protected"] = [144+i for i in protected]
    return result


def evaluate(grades,protected):
    before,after = grades["contrast"],grades["boundary"]
    check(len(before)==len(after)==672,"coverage")
    results = {}
    for group,ids in groups(protected).items():
        a,b = [{i:bank[i] for i in ids} for bank in (before,after)]
        summary = transfer.changes(list(a.values()),list(b.values()))
        if group not in ("history","protected"):
            pairs = tuple(zip(ids[::2],ids[1::2],strict=True))
            check(all(i%2==0 and j==i+1 for i,j in pairs),"pair drift")
            counts = paired_checks.compare_pairs(pairs,a,b)
            summary.update(pairs=asdict(counts),head=[sum(bank[i]=="pass" for i,_ in pairs)
                                                    for bank in (a,b)],
                           drop=[sum(bank[j]=="pass" for _,j in pairs) for bank in (a,b)])
        results[group] = summary
    results["passed"] = all(results[g]["pairs"]["gained"] for g in ("joined","split")) and not any(
        group["losses"] for group in results.values())
    return results


def audit(out,spec,paths):
    check(spec==r.read(out/"plan.json"),"manifest drift")
    rules,memo = {},{}
    for t in spec["tasks"]:
        if tuple(t[:4]) not in rules:
            rules[tuple(t[:4])] = transfer.specification(t)[1:]
    def grade(task,line,extra):
        key = tuple(task[:4])
        if (key,line,extra) not in memo:
            verify = range_checks.verify if extra else transfer.verify
            a,b = [verify(*task[2:4],line,fn,limit=64) for fn in rules[key]]
            check(a==b,"oracle disagreement")
            memo[key,line,extra] = a.status
        return memo[key,line,extra]
    for fmt in spec["formats"]:
        banks = {}
        file = f"{fmt}-contrast.json"
        for arm in paths:
            new,old = [r.read(out/f"{fmt}-{arm}-{section}.json") for section in ("new","old")]
            check(len(new)==144,"new size")
            if arm=="contrast":
                history = r.read(prior.SOURCE/file)
                check(old==history[:32] and new[80:]==r.read(WORDING/file)[:64],"control drift")
                old = history
            banks[arm] = new+old
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
            {x[0] for bank in banks.values() for row in bank for x in row})
        grades,extra = {},{}
        for name,bank in banks.items():
            results,added = [],[]
            for i,(task,n,row) in enumerate(zip(spec["tasks"],spec["lengths"],bank,strict=True)):
                line = transfer.line(row,pieces,n)
                state = grade(task,line,False)
                if state=="unsupported" and grade(task,line,True)=="pass":
                    added.append(i)
                results.append(state)
            grades[name],extra[name] = results,added
        yield dict(format=fmt,results=evaluate(grades,spec["protected"]),extra=extra,grades=grades)


if __name__=="__main__":
    spec,paths = setup()
    for row in audit(Path(sys.argv[1]),spec,paths):
        print(json.dumps(row),flush=True)
