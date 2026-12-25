"""Locate the first changed decision on each originally correct selected line."""
from collections import Counter
import json
from pathlib import Path
import sys

from tagged_transfer import r, check, ROOT, fit
from audit_precision_bank import specification
from slie_cpp.slice_checks import verify


def changed(a,b):
    for pos,(x,y) in enumerate(zip(a,b),1):
        if x!=y:
            return pos
    return None if len(a)==len(b) else min(len(a),len(b))+1


def retention(out):
    source = r.read(fit.SOURCE/"plan.json")
    plan = r.read(out/"plan.json")
    check(plan["tasks"][:48]==source["tasks"] and
          plan["guards"]==r.read(ROOT/"plan.json")["selected"],"guard plan")
    check(len({i for i,_ in plan["guards"]})==16,"guard count")
    for arm in ("narrow","matched","uniform"):
        counts = Counter()
        for i,fmt in plan["guards"]:
            task = source["tasks"][i]
            oracles = specification(task)[1:]
            def result(row):
                text = b"".join(bytes.fromhex(x[1]) for x in row)
                first,sep,_ = text.partition(b"\n")
                a,b = [verify(*task[2:4],first+sep,fn,limit=64) for fn in oracles]
                check(a==b,"oracle disagreement")
                return a.status
            parent = r.read(out/f"{fmt}-parent.json")[i]
            child = r.read(out/f"{fmt}-{arm}.json")[i]
            original = r.read(fit.SOURCE/f"{fmt}.json")[i]["rows"]
            check(parent==[x[:5] for x in original[:len(parent)]] and result(parent)=="pass",
                  "original guard mismatch")
            position = changed([x[0] for x in parent],[x[0] for x in child])
            kind = "same" if position is None else "before" if position==1 else "second_or_third" if position<=3 else "later"
            status = result(child)
            counts[(kind,status)] += 1
            yield dict(index=i,format=fmt,arm=arm,first_change=position,status=status)
        print(arm,counts,file=sys.stderr)


if __name__=="__main__":
    for record in retention(Path(sys.argv[1])):
        print(json.dumps(record))
