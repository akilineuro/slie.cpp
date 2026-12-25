"""Measure instruction pairs across a crossed function and parameter name panel."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

import contrast_fit as fit
import decision_transfer as prior
from contrast_fit import r,check,transfer
from slie_cpp import paired_checks

ROOT = Path("runs/contrast-fit-01")


def cross(tasks):
    for mode,step,left,right,text in tasks:
        a,b = {"samples":("series","count"),"series":("samples","num")}[left]
        name,tail = text.split("(",1)
        yield [mode,step,a,b,name+"("+tail.replace(left,a).replace(right,b)]


def pair_ids(tasks,start):
    pairs = []
    for i in range(8):
        a = start+i
        mode,step,left,right,text = tasks[a]
        check(mode=="head" and step==i+2 and text.count("Retain")==1 and
              tasks[a+8]==["drop",step,left,right,text.replace("Retain","Skip")],"pair drift")
        pairs.append((a,a+8))
    return tuple(pairs)


def setup():
    recipe = fit.run(ROOT,False)
    old = r.read(fit.OLD/"plan.json")
    for path,digest in old["inputs"].items():
        check(r.t.digest(path)==digest,"prior drift "+path)
    paths = dict(parent=fit.base.PARENT,compact=fit.COMPACT/"compact.slie",contrast=ROOT/"contrast.slie")
    tests = recipe["tests"]+list(cross(recipe["tests"]))
    tasks = old["tasks"]+tests
    check(len({t[-1] for t in tasks})==len(tasks)==528,"overlap")
    prefix = old["prefix"]
    head, = r.encode([prefix])
    lengths = list(old["lengths"])
    for i in range(0,len(tests),32):
        for ids in r.encode([prefix+t[-1] for t in tests[i:i+32]]):
            check(ids[:2048]==head and 2048<len(ids)<=2144,"prefix")
            lengths.append(len(ids))
    check(len(lengths)==528,"coverage")
    for i in range(368,528,16):
        pair_ids(tasks,i)
    files = [__file__,fit.OLD/"plan.json",ROOT/"plan.json",*paths.values(),transfer.__file__,
             os.environ["SLIE_LIBRARY"],paired_checks.__file__,
             *(fit.OLD/f"{fmt}-{arm}.json" for fmt in old["formats"] for arm in ("compact","parent"))]
    return dict(tasks=tasks,prefix=prefix,formats=old["formats"],protected=old["protected"],
                lengths=lengths,inputs={str(p):r.t.digest(p) for p in files}),paths


def generate(out,spec,paths):
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            for name,path in paths.items():
                raw = path.read_bytes()
                slot = e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
                try:
                    start = 0 if name=="contrast" else 368
                    rows = transfer.collect(e,slot,dict(spec,tasks=spec["tasks"][start:]))
                    (out/f"{fmt}-{name}.json").write_text(json.dumps(rows))
                    print(fmt,name,len(rows),file=sys.stderr,flush=True)
                finally:
                    check(e._retire(slot),"retire")


def evaluate(spec,grades):
    tasks = spec["tasks"]
    results = {}
    for name in ("compact","contrast"):
        base,child = grades["parent"],grades[name]
        results[name] = report = {}
        for start in range(368,528,16):
            pairs = pair_ids(tasks,start)
            a,b = [{i:bank[i] for pair in pairs for i in pair} for bank in (base,child)]
            data = paired_checks.compare_pairs(pairs,a,b)
            key = tasks[start][-1].split("(")[0][4:]+"_"+tasks[start][2]
            check(key not in report,"duplicate cell")
            report[key] = dict(**asdict(data),improved=data.improved,
                               head=transfer.changes([a[i] for i,_ in pairs],[b[i] for i,_ in pairs]),
                               drop=transfer.changes([a[i] for _,i in pairs],[b[i] for _,i in pairs]))
        check(set(list(report)[2:])=={name+"_"+arg for name in fit.NAMES for arg in ("series","samples")},
              "incomplete factorial panel")
        eligible = all(x["improved"] for x in list(report.values())[2:])
        for label,(lo,hi) in dict(prior.PANELS,near=(336,368),training=(368,400),
                                  reserved=(400,464),crossed=(464,528)).items():
            report[label] = transfer.changes(base[lo:hi],child[lo:hi])
        report["protected"] = transfer.changes(*[[bank[i] for i in spec["protected"]] for bank in (base,child)])
        report["passed"] = eligible and not transfer.changes(base,child)["losses"]
    return results


def audit(out,spec,paths):
    check(spec==r.read(out/"plan.json"),"plan drift")
    rules = [transfer.specification(t)[1:] for t in spec["tasks"]]
    for fmt in spec["formats"]:
        banks = {name:r.read(out/f"{fmt}-{name}.json") for name in paths}
        for name in ("parent","compact"):
            file = f"{fmt}-{name}.json"
            old = r.read(fit.OLD/file)
            check(banks[name][:32]==old[-32:],"overlap drift")
            if name=="parent":
                old = r.read(prior.NUMERIC/file)+r.read(prior.OLD/file)+old
            check(len(old)==400,"control length")
            banks[name] = old[:368]+banks[name]
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                 {x[0] for bank in banks.values() for row in bank for x in row})
        grades = {}
        for name,bank in banks.items():
            results = []
            for row,n,t,checks in zip(bank,spec["lengths"],spec["tasks"],rules,strict=True):
                line = transfer.line(row,pieces,n)
                a,b = [transfer.verify(*t[2:4],line,fn,limit=64) for fn in checks]
                check(a==b,"oracle disagreement")
                results.append(a.status)
            grades[name] = results
        yield dict(format=fmt,arms=evaluate(spec,grades))


if __name__=="__main__":
    check(sys.argv[1] in ("run","audit"),"mode")
    spec,paths = setup()
    out = Path(sys.argv[2])
    if sys.argv[1]=="run":
        generate(out,spec,paths)
    for row in audit(out,spec,paths):
        print(json.dumps(row),flush=True)
