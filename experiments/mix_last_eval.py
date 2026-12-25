"""Trace the third update against the same rank-16 controls and both intermediates."""
from dataclasses import asdict
import csv
import json
import sys
from mix_last_fit import ROOT, SOURCE, selected_parent, FULL, prior, identity, check, r, save
from mix_last_scale import select, score
from first_scale_collect import settings, generate, base
from plain_guard_eval import batch, reference, compare_versions, screen, check_controls, replay, diagnose
from replay_trial import panels, subset
import divergence_fit as bank
from divergence_transfer import panel as transfer
from unique_reference import evaluate as unique
from slie_cpp.loss_history import attribute_losses


def trial(run):
    path,chosen,rows = select(False)
    combined,ancestors,held,ids = panels(bank)
    spec = subset(combined,list(range(272)))
    fresh,_,_ = transfer()
    check(fresh==r.read(bank.ROOT/"transfer-plan.json")["spec"] and fresh["prefix"]==combined["prefix"],
          "transfer panel")
    full_panel = dict(combined,**{k:combined[k]+fresh[k] for k in ("tasks","lengths")})
    second = SOURCE/"answers.json"
    check(r.t.digest(second)==r.read(SOURCE/"report.json")["trace"],"mixed answers")
    previous = r.read(second)["bank"]
    original = bank.prior.ROOT/"last/answers.json"
    check(r.t.digest(original)==r.read(original.parent/"report.json")["digest"],"comparison branch")
    files = [__file__,second,original,ROOT/"selection.json",path,"experiments/stride_batch_grade.py",
             "experiments/count_replay_eval.py","python/slie_cpp/loss_history.py","experiments/unique_reference.py",
             bank.BANK/"parent.json",bank.BANK/"retention.json",bank.ROOT/"transfer-report.json"]
    manifest = {str(p):r.t.digest(p) for p in files}
    dest = ROOT/"answers.json"
    if run:
        check(not dest.exists(),"existing generation")
        save(dest,dict(manifest=manifest,bank=generate(path,full_panel)))
    saved = r.read(dest)
    check(saved["manifest"]==manifest and len(saved["bank"])==569,"candidate trace")
    banks = dict(start=ancestors["start"],middle=ancestors["parent"],parent=previous[:272],
                 child=saved["bank"][:272],control=r.read(original)["bank"])
    held.update(mix=previous[272:441],child=saved["bank"][272:441])
    transfer_file = bank.ROOT/"transfer-parent.json"
    check(r.t.digest(transfer_file)==r.read(bank.ROOT/"transfer-report.json")["parent"]["trace"],"transfer parent")
    tests = dict(parent=r.read(transfer_file)["bank"],mix=previous[441:],child=saved["bank"][441:])
    grade = batch if run else lambda spec,groups:unique(spec,groups)[0]
    verdicts,_,answers = grade(subset(combined,list(range(272,441))),held)
    check(all(m=="pass" for k in ("parent","mix") for m in verdicts[k]),"retention controls")
    retention = dict(total=len(ids),lost=[i for i,m in zip(ids,verdicts["child"],strict=True) if m!="pass"],
                     changed=[i for i,a,b in zip(ids,answers["parent"],answers["child"],strict=True) if a!=b])
    marks,_,_ = grade(fresh,tests)
    wins = {k:{i for i,v in enumerate(row) if v=="pass"} for k,row in marks.items()}
    external = dict(total=len(wins["child"]),lost=sorted(wins["parent"]-wins["child"]),
                    gained=sorted(wins["child"]-wins["parent"]),lost_vs_mix=sorted(wins["mix"]-wins["child"]))
    tsv = ROOT/"scores.tsv"
    models = dict(parent=selected_parent(),child=path,full=FULL)
    score(run,tsv,models,[v for _,_,_,v in rows])
    # Only parent and selected candidate have direct traces in this comparison.
    with tsv.open() as f:
        records = list(csv.DictReader(f,delimiter="\t"))
    tables = {}
    for name,model in models.items():
        digest = identity(model)
        table = [v for v in records if v["adapter"]==digest]
        tables[name] = dict(nll=float(table[26]["nll"]),margin=float(table[26]["margin"]))
        if name!="full":
            tables[name]["diagnosis"] = diagnose(rows,table,banks[name][:16])
    fit = r.read(ROOT/"fit.json")["info"]
    check([i for i,row in enumerate(rows) if row[2]]==[26] and
          abs(tables["parent"]["nll"]-float(fit["initial_nll"]))<.001 and
          abs(tables["full"]["nll"]-float(fit["training_nll"]))<.001 and
          tables["child"]["margin"]==chosen["margin"],"loss or margin")
    grades,extras,lines = grade(spec,banks)
    ancestors = ("start","middle","parent")
    def part(lo,hi):
        g = {k:v[lo:hi] for k,v in grades.items()}
        e = {k:[i-lo for i in vals if lo<=i<hi] for k,vals in extras.items()}
        history = compare_versions(g,e,ancestors,hi-lo-128)
        def new(a,b):
            return [i for i in range(hi-lo-128,hi-lo) if g[a][i]!="pass" and g[b][i]=="pass"]
        changes = [(new("child",k),new(k,"child")) for k in ancestors]
        attribution = attribute_losses(changes,history)
        return g,e,dict(history=asdict(history),losses=asdict(attribution),passed=history.passed,
                        gains_vs_control=new("control","child"),losses_vs_control=new("child","control"),
                        correct=g["child"][-128:].count("pass"))
    marks,extra,dev = part(0,144)
    _,_,cal = part(144,272)
    changed = {k:[i-144 for i in range(144,272) if grades[k][i]=="pass" and
                  lines[k][i]!=lines["child"][i]] for k in ancestors}
    comparisons = {k:screen(marks[k],marks["child"],extra[k],extra["child"]) for k in ancestors}
    original = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    checks = replay(ROOT,original,sum(original["pairs"],[]),run,path)
    checks["int4"] = check_controls(lines["parent"][:16],lines["child"][:16],grades["parent"][:16])
    passed = (not retention["lost"] and not external["lost"] and not external["lost_vs_mix"] and dev["passed"] and cal["passed"] and not any(changed.values()) and
              all(v["passed"] for v in comparisons.values()) and not any(v["changed"] for v in checks.values())
              and not tables["child"]["diagnosis"]["failures"])
    result = dict(retention=retention,transfer=external,tables=tables,comparisons=comparisons,checks=checks,dev=dev,cal=cal,changed=changed,
                  passed=passed,digest=r.t.digest(dest))
    if run:
        save(ROOT/"report.json",result)
    check(json.loads(json.dumps(result))==r.read(ROOT/"report.json"),"audit")
    print(chosen,dev["correct"],cal["correct"],checks,retention,external,passed)


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    trial(sys.argv[1]=="run")
