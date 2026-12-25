"""Score numeric updates against parent controls and two reserved stride sets."""
import json
import os
from pathlib import Path
import sys

from numeric_fit import PARENT, SOURCE, check, r, run, transfer
from precision_bank import PREFIX

ROOT = Path("runs/numeric-fit-01")
PANELS = {"prior":(0,112),"ordinal":(112,144),"numeric":(144,176),
          "new_names":(176,208),"new_steps":(208,240)}


def setup():
    recipe = run(ROOT,False)
    source = r.read(SOURCE/"plan.json")
    paths = dict(parent=PARENT,first=ROOT/"first.slie",digit=ROOT/"digit.slie")
    tasks = source["tasks"]+recipe["tests"]
    prefix = source["prefix"]
    head, = r.encode([prefix])
    lengths = []
    for start in range(0,len(tasks),32):
        for row in r.encode([prefix+t[-1] for t in tasks[start:start+32]]):
            check(row[:PREFIX]==head and PREFIX<len(row)<=PREFIX+96,"prompt")
            lengths.append(len(row))
    check(len(lengths)==len(tasks)==240 and lengths[:176]==source["lengths"],"bank")
    files = [__file__,transfer.__file__,ROOT/"plan.json",*paths.values(),os.environ["SLIE_LIBRARY"]]
    return dict(tasks=tasks,prefix=prefix,lengths=lengths,formats=source["formats"],
                inputs={str(p):r.t.digest(p) for p in files}),paths


def audit(out,spec,paths):
    check(spec==r.read(out/"plan.json"),"plan mismatch")
    rules = [transfer.specification(t)[1:] for t in spec["tasks"]]
    for fmt in spec["formats"]:
        banks = {name:r.read(out/f"{fmt}-{name}.json") for name in paths}
        check(banks["parent"][:176]==r.read(SOURCE/f"{fmt}-parent.json"),"control drift")
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                 {x[0] for bank in banks.values() for row in bank for x in row})
        statuses = {}
        for name,bank in banks.items():
            results = []
            for row,size,task,oracles in zip(bank,spec["lengths"],spec["tasks"],rules,strict=True):
                line = transfer.line(row,pieces,size)
                a,b = [transfer.verify(*task[2:4],line,fn,limit=64) for fn in oracles]
                check(a==b,"disagreement")
                results.append(a.status)
            statuses[name] = results
        for panel,(lo,hi) in PANELS.items():
            base,a,b = [statuses[k][lo:hi] for k in ("parent","first","digit")]
            yield dict(format=fmt,panel=panel,first=transfer.changes(base,a),
                       digit=transfer.changes(base,b),paired=transfer.changes(a,b))


if __name__=="__main__":
    check(sys.argv[1] in ("run","audit"),"mode")
    spec,paths = setup()
    out = Path(sys.argv[2])
    if sys.argv[1]=="run":
        transfer.generate(out,spec,paths)
    for row in audit(out,spec,paths):
        print(json.dumps(row),flush=True)
