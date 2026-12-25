"""Check the chain of direct answers and replay controls across three KV formats."""
import csv
import json
import sys

from stride_update import ROOT, PARENT, build, validate, r, fit, first, prior, transfer, check
from repair_gap_eval import CLI, panel, DEST, grade, generate, metrics, screen, score_rows


def check_controls(before,after,passed):
    check(len(before)==len(after)==16 and len(passed)==16,"control coverage")
    protected = [i for i,status in enumerate(passed) if status=="pass"]
    return dict(protected=len(protected),changed=[i for i in protected if before[i]!=after[i]])


def replay(spec,ids,run,path):
    controls = dict(spec,tasks=spec["tasks"][:16],lengths=spec["lengths"][:16])
    results = {}
    for fmt in ("fp32","int8"):
        dest = ROOT/f"{fmt}.json"
        if run:
            check(not dest.exists(),"existing replay")
            with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                            public_prefix=spec["prefix"],kv_format=fmt) as engine:
                raw = path.read_bytes()
                slot = engine._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
                try:
                    bank = transfer.collect(engine,slot,controls)
                finally:
                    check(engine._retire(slot),"retire")
            with dest.open("x") as f:
                json.dump(dict(bank=bank,adapter=r.t.digest(path),format=fmt),f)
        saved = r.read(dest)
        check(saved["adapter"]==r.t.digest(path) and saved["format"]==fmt,"replay identity")
        source = r.read(fit.BASE/f"{fmt}.json")
        grades,_,lines = grade(controls,dict(original=[source[i] for i in ids[:16]],child=saved["bank"]))
        result = check_controls(lines["original"],lines["child"],grades["original"])
        check(result["protected"]=={"fp32":10,"int8":9}[fmt],"replay count")
        results[fmt] = result
    return results


def chain(grades,extras):
    check(set(grades)==set(extras)=={"original","paired","parent","child"},"missing ancestor")
    return {key:screen(grades[key],grades["child"],extras[key],extras["child"])
            for key in ("original","paired","parent")}


def evaluate(run):
    plan,_,rows = build()
    info = validate(plan)
    full = panel()
    check(r.read(DEST/"parent/plan.json")==dict(full,adapter=r.t.digest(first.PARENT)),"original panel")
    ids = sum(full["pairs"],[])+list(range(1312,1440))
    spec = dict(full,tasks=[full["tasks"][i] for i in ids],lengths=[full["lengths"][i] for i in ids])
    parent = r.read(prior.ROOT/"answers.json")
    paired = r.read(first.ROOT/"answers.json")
    check(parent["manifest"]["panel"]==paired["manifest"]["panel"]==spec,"panels")
    paths = dict(parent=PARENT,child=ROOT/"child.slie")
    files = [__file__,CLI,*paths.values(),prior.ROOT/"report.json",first.ROOT/"answers.json",
             prior.ROOT/"answers.json",DEST/"parent/int4-fresh.json",
             *[fit.BASE/f"{fmt}.json" for fmt in ("fp32","int8","int4")]]
    manifest = dict(spec=spec,inputs={str(p):r.t.digest(p) for p in files})
    dest = ROOT/"answers.json"
    if run:
        check(not dest.exists(),"existing bank")
        bank = generate(paths["child"],spec)
        with dest.open("x") as f:
            json.dump(dict(manifest=manifest,bank=bank),f)
    saved = r.read(dest)
    check(saved["manifest"]==manifest,"trace inputs")
    original = r.read(fit.BASE/"int4.json")
    banks = dict(original=[original[i] for i in ids[:16]]+r.read(DEST/"parent/int4-fresh.json"),
                 paired=paired["bank"],parent=parent["bank"],child=saved["bank"])
    table = score_rows(ROOT/"scores.tsv",rows,paths,banks,run)
    scores = metrics(rows,table,info)
    with (ROOT/"scores.tsv").open() as f:
        records = list(csv.DictReader(f,delimiter="\t"))
    margins = {name:[float(v["margin"]) for v in records
                     if v["adapter"]==info[key] and rows[int(v["row"])][2]]
               for name,key in (("parent","parent_id"),("child","adapter_id"))}
    check(all(len(v)==3 for v in margins.values()),"stride coverage")
    grades,extras,lines = grade(spec,banks)
    old = r.read(prior.ROOT/"report.json")["comparison"]
    for key,reference in (("original","original"),("paired","parent")):
        check(screen(grades[key],grades["parent"],extras[key],extras["parent"])==old[reference],"prior grades")
    comparisons = chain(grades,extras)
    controls = replay(spec,ids,run,paths["child"])
    controls["int4"] = check_controls(lines["parent"][:16],lines["child"][:16],grades["parent"][:16])
    check(controls["int4"]["protected"]==13,"training line coverage")
    passed = (not scores["child"]["lost"] and not scores["child"]["remaining"]
              and not any(v["changed"] for v in controls.values()) and all(v["passed"] for v in comparisons.values()))
    return dict(scores=scores,margins=margins,comparison=comparisons,controls=controls,
                development=grades["child"][16:].count("pass"),passed=passed)


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    data = evaluate(sys.argv[1]=="run")
    dest = ROOT/"report.json"
    if sys.argv[1]=="run":
        with dest.open("x") as f:
            json.dump(data,f)
    check(r.read(dest)==data,"report mismatch")
    print(json.dumps(data))
