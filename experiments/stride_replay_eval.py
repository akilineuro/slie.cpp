"""Replay a frozen training-only selection against the development history."""
from dataclasses import asdict
import json
import sys

from stride_update import r, first, prior, fit, check, transfer
from stride_replay import ROOT, PARENT, build, validate
from stride_update import ROOT as SOURCE
from stride_update_eval import metrics, score_rows
from stride_update_eval import grade, chain, generate, DEST, check_controls
from slie_cpp.retention import compare_history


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


def compare_replay(spec,banks,ids):
    grades,_,lines = grade(spec,banks)
    check([i for i,v in enumerate(grades["parent"]) if v=="pass"]==ids,"replay labels")
    return {k:dict(correct=g.count("pass"),lost=[i for i in ids if g[i]!="pass"],
                   changed=[i for i in ids if lines[k][i]!=lines["parent"][i]])
            for k,g in grades.items()}


def evaluate(run):
    plan,_,rows = build()
    info = validate(plan)
    path = ROOT/"child.slie"
    source = SOURCE/"child.slie"
    metadata = r.read(SOURCE/"answers.json")["manifest"]
    check(all(r.t.digest(k)==v for k,v in metadata["inputs"].items()),"full trial files")
    spec = metadata["spec"]
    replay_data = r.read(ROOT/"replay.json")
    other = replay_data["manifest"]["spec"]
    check(spec["prefix"]==other["prefix"],"prefix")
    files = [__file__,path,source,SOURCE/"answers.json",ROOT/"plan.json",ROOT/"replay.json",
             "experiments/stride_update_eval.py","python/slie_cpp/retention.py"]
    manifest = {str(p):r.t.digest(p) for p in files}
    dest = ROOT/"answers.json"
    if run:
        check(not dest.exists(),"existing answers")
        data = dict(manifest=manifest,bank=generate(path,spec),child=generate(path,other),
                    unguarded=generate(source,other))
        with dest.open("x") as f:
            json.dump(data,f)
    saved = r.read(dest)
    check(saved["manifest"]==manifest,"control inputs")
    results = compare_replay(other,dict(parent=replay_data["bank"],child=saved["child"],
                                        unguarded=saved["unguarded"]),plan["ids"])
    original = r.read(fit.BASE/"int4.json")
    banks = dict(original=[original[i] for i in sum(spec["pairs"],[])]+r.read(DEST/"parent/int4-fresh.json"),
                 paired=r.read(first.ROOT/"answers.json")["bank"],
                 parent=r.read(prior.ROOT/"answers.json")["bank"],child=saved["bank"])
    table = score_rows(ROOT/"scores.tsv",rows,dict(parent=PARENT,child=path),banks,run)
    scores = metrics(rows,table,info)
    grades,extra,lines = grade(spec,banks)
    versions = chain(grades,extra)
    def dev(k):
        return {i:grades[k][i] for i in range(16,144)},tuple(i for i in extra[k] if i>=16)
    candidate,additional = dev("child")
    history = compare_history((dev(k) for k in ("original","paired","parent")),candidate,
                              candidate_extra=additional)
    controls = replay(spec,sum(spec["pairs"],[]),run,path)
    controls["int4"] = check_controls(lines["parent"][:16],lines["child"][:16],grades["parent"][:16])
    check(controls["int4"]["protected"]==13,"training coverage")
    passed = history.passed and not any(v["changed"] for v in controls.values())
    passed = passed and not any(results["child"][k] for k in ("lost","changed"))
    passed = passed and not scores["child"]["lost"] and not scores["child"]["remaining"]
    return dict(replay=results,scores=scores,versions=versions,history=asdict(history),controls=controls,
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
