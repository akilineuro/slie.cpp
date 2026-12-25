"""Compare narrow and broad replay under identical serving conditions."""
import json
import os
from pathlib import Path
import sys

import precision_transfer as transfer
import tagged_fit as fit
from precision_bank import check, r, plan, PREFIX

ROOT = Path("runs/tagged-fit-01")
OLD = Path("runs/activation-transfer-01")


def setup():
    recipe = fit.run(ROOT,False)
    source = plan()
    tasks = source["tasks"]+recipe["tests"]
    prefix = source["prefix"]
    head,*rows = r.encode([prefix]+[prefix+t[-1] for t in tasks])
    check(len(head)==PREFIX and len(rows)==80 and all(
        row[:PREFIX]==head and PREFIX<len(row)<=PREFIX+96 for row in rows),"prompt")
    paths = dict(parent=fit.prior.old.PARENT,narrow=fit.BASE/"filtered.slie",
                 matched=ROOT/"matched.slie",uniform=ROOT/"uniform.slie")
    files = [__file__,transfer.__file__,ROOT/"plan.json",*paths.values(),os.environ["SLIE_LIBRARY"],
             *(OLD/f"{fmt}-{arm}.json" for fmt in source["formats"] for arm in ("parent","filtered"))]
    return dict(tasks=tasks,prefix=prefix,lengths=list(map(len,rows)),formats=source["formats"],
                guards=recipe["selected"],inputs={str(p):r.t.digest(p) for p in files}),paths


def audit(out,spec,paths):
    for fmt in spec["formats"]:
        for name,old in [("parent","parent"),("narrow","filtered")]:
            check(r.read(out/f"{fmt}-{name}.json")[:48]==r.read(OLD/f"{fmt}-{old}.json")[:48],
                  "source controls changed")
    for row in transfer.audit(out,spec,paths):
        if row["panel"]=="source":
            guards = [i for i,f in spec["guards"] if f==row["format"]]
            row.update(guards=guards,guard_losses=sorted(set(guards)&set(row["losses"])))
        yield row


if __name__=="__main__":
    check(sys.argv[1] in ("run","audit"),"mode")
    out = Path(sys.argv[2])
    spec,paths = setup()
    if sys.argv[1]=="run":
        transfer.generate(out,spec,paths)
    for row in audit(out,spec,paths):
        print(json.dumps(row),flush=True)
