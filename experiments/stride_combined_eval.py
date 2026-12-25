"""Check the frozen combination against individual treatments and the parent chain."""
import csv
from dataclasses import asdict
import json
import math
import sys

from stride_combined import ROOT, SOURCE, FULL, artifact, select, identity, examples
from stride_margin import ROOT as REDUCED
from stride_target_eval import review
from stride_target import PARENT, build, validate
from stride_risk import collect
from stride_update import ROOT as BASE, r, first, prior, fit, check, transfer
from stride_update_eval import grade, chain, generate, DEST, check_controls, score_rows
from slie_cpp.retention import compare_history


def check_margins(path,digest,rows,expected):
    wanted = {k:v for k,(_,_,train,v) in enumerate(rows) if train}
    check(list(wanted.values())==examples(),"selection positions")
    observed = {}
    with path.open() as f:
        for rec in csv.DictReader(f,delimiter="\t"):
            i = int(rec["row"])
            if rec["adapter"]!=digest or i not in wanted:
                continue
            v = wanted[i]
            check(i not in observed and int(rec["position"])==len(v)-3 and
                  int(rec["target"])==v[-2] and int(rec["reference"])==v[-1],"decision alignment")
            observed[i] = float(rec["margin"])
    check(set(observed)==set(wanted) and [observed[i] for i in wanted]==expected,"margin mismatch")


def token_metrics(rows,table):
    selected = [k for k,(_,_,train,_) in enumerate(rows) if train]
    check(len(rows)==112 and len(selected)==3 and set(table)=={"parent","child"},"coverage")
    result = {}
    for key,values in table.items():
        check(set(values)==set(range(len(rows))),"incomplete ranks")
        bad = [k for k in range(len(rows)) if values[k][0]!=1]
        if key=="parent":
            check(bad==selected,"parent errors")
        result[key] = dict(nll=math.fsum(values[k][1] for k in selected)/len(selected),
                           remaining=[k for k in bad if k in selected],
                           lost=[k for k in bad if k not in selected])
    return result


def difference(before,after):
    check(len(before)==len(after)==128 and set(before+after)<={"pass","wrong","unsupported"},"panel")
    def gains(a,b):
        return [16+i for i,(x,y) in enumerate(zip(a,b)) if x!="pass" and y=="pass"]
    return dict(gains=gains(before,after),losses=gains(after,before))


def replay(root,spec,ids,run,path):
    controls = dict(spec,tasks=spec["tasks"][:16],lengths=spec["lengths"][:16])
    results = {}
    for fmt in ("fp32","int8"):
        dest = root/f"{fmt}.json"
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
        grades,_,lines = grade(controls,dict(original=[source[i] for i in ids],child=saved["bank"]))
        result = check_controls(lines["original"],lines["child"],grades["original"])
        check(result["protected"]=={"fp32":10,"int8":9}[fmt],"replay count")
        results[fmt] = result
    return results


def evaluate(run):
    amount = select(False)
    path = artifact(amount)
    calibration = collect(False)
    report,other,known,_ = calibration
    plan,_,rows = build(calibration)
    info = validate(plan)
    margins = r.read(ROOT/"selection.json")["scores"]
    check_margins(SOURCE/"scores.tsv",identity(FULL),rows,margins["1000"])
    base = r.read(BASE/"answers.json")
    metadata = base["manifest"]
    check(all(r.t.digest(k)==v for k,v in metadata["inputs"].items()),"full trial files")
    spec = metadata["spec"]
    ids = sum(spec["pairs"],[])
    check(len(ids)==16 and spec["prefix"]==other["prefix"],"panel")
    files = [__file__,path,ROOT/"selection.json",SOURCE/"scores.tsv",SOURCE/"plan.json",
             SOURCE/"answers.json",BASE/"answers.json",REDUCED/"answers.json",
             "experiments/stride_target_eval.py","experiments/stride_update_eval.py",
             "python/slie_cpp/retention.py"]
    manifest = {str(p):r.t.digest(p) for p in files}
    dest = ROOT/"answers.json"
    if run:
        check(not dest.exists(),"existing answers")
        data = dict(manifest=manifest,bank=generate(path,spec),child=generate(path,other))
        with dest.open("x") as f:
            json.dump(data,f)
    saved = r.read(dest)
    check(saved["manifest"]==manifest,"control inputs")
    results = review(report,other,dict(**known,child=saved["child"]),plan["positions"])
    original = r.read(fit.BASE/"int4.json")
    banks = dict(original=[original[i] for i in ids]+r.read(DEST/"parent/int4-fresh.json"),
                 paired=r.read(first.ROOT/"answers.json")["bank"],
                 parent=r.read(prior.ROOT/"answers.json")["bank"],child=saved["bank"])
    table = score_rows(ROOT/"scores.tsv",rows,dict(parent=PARENT,child=path),banks,run)
    check_margins(ROOT/"scores.tsv",identity(path),rows,margins[str(amount)])
    scores = token_metrics(rows,table)
    check(abs(scores["parent"]["nll"]-float(info["initial_nll"]))<.001,"parent NLL")
    alternatives = {}
    for label,folder in (("targeted",SOURCE),("reduced",REDUCED)):
        prior_run = r.read(folder/"answers.json")
        check(prior_run["manifest"][str(BASE/"answers.json")]==r.t.digest(BASE/"answers.json"),"prior panel")
        alternatives[label] = prior_run["bank"]
    grades,extra,lines = grade(spec,dict(**banks,**alternatives))
    comparisons = {k:difference(grades[k][16:],grades["child"][16:]) for k in alternatives}
    versions = chain({k:grades[k] for k in banks},{k:extra[k] for k in banks})
    def dev(k):
        return {i:grades[k][i] for i in range(16,144)},tuple(i for i in extra[k] if i>=16)
    candidate,additional = dev("child")
    history = compare_history((dev(k) for k in ("original","paired","parent")),candidate,
                              candidate_extra=additional)
    controls = replay(ROOT,spec,ids,run,path)
    controls["int4"] = check_controls(lines["parent"][:16],lines["child"][:16],grades["parent"][:16])
    check(controls["int4"]["protected"]==13,"training coverage")
    passed = history.passed and not any(v["changed"] for v in controls.values())
    passed = passed and not any(results["child"][k] for k in ("lost","changed"))
    passed = passed and not scores["child"]["lost"] and not scores["child"]["remaining"]
    return dict(selected=amount,replay=results,scores=scores,versions=versions,
                comparisons=comparisons,history=asdict(history),controls=controls,
                development=grades["child"][16:].count("pass"),
                passed=passed and all(v["passed"] for v in versions.values()))


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    result = evaluate(sys.argv[1]=="run")
    dest = ROOT/"report.json"
    if sys.argv[1]=="run":
        with dest.open("x") as f:
            json.dump(result,f)
    check(r.read(dest)==json.loads(json.dumps(result)),"result mismatch")
    print(json.dumps(result))
