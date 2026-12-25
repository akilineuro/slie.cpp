"""Recheck all 569 generations versus the source after training-only rank selection."""
import csv
import sys
from compact_select import ROOT, SOURCE, TIP, artifact, inputs, check, identity, r, save
from mix_last_eval import panels, bank, transfer, generate, batch, unique, replay, base, diagnose


def panel():
    combined,_,_,ids = panels(bank)
    fresh,_,_ = transfer()
    check(fresh==r.read(bank.ROOT/"transfer-plan.json")["spec"] and fresh["prefix"]==combined["prefix"],
          "transfer identity")
    return dict(combined,**{k:combined[k]+fresh[k] for k in ("tasks","lengths")}),ids


def selected():
    result = r.read(ROOT/"selection.json")
    n = result["chosen"]
    check(n is not None and r.t.digest(ROOT/"scores.tsv")==result["trace"],"rank selection")
    stats, = [s for s in result["stats"] if s["rank"]==n]
    check(stats["digest"]==r.t.digest(artifact(n)),"candidate changed")
    return artifact(n)


def evaluate(run):
    path = selected()
    spec,ids = panel()
    old = r.read(SOURCE/"answers.json")
    check(r.t.digest(SOURCE/"answers.json")==r.read(SOURCE/"report.json")["digest"] and
          all(r.t.digest(k)==v for k,v in old["manifest"].items()),"source trace")
    files = [__file__,TIP,path,SOURCE/"answers.json",ROOT/"selection.json",
             "experiments/unique_reference.py","experiments/stride_batch_grade.py","experiments/count_replay_eval.py"]
    manifest = {str(p):r.t.digest(p) for p in files}
    dest = ROOT/"answers.json"
    if run:
        check(not dest.exists(),"existing answers")
        save(dest,dict(inputs=manifest,bank=generate(path,spec)))
    candidate = r.read(dest)
    check(candidate["inputs"]==manifest and len(candidate["bank"])==569,"candidate answers")
    samples = dict(source=old["bank"],compact=candidate["bank"])
    original = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    controls = replay(ROOT,original,sum(original["pairs"],[]),run,path)
    for fmt in ("fp32","int8"):
        source = r.read(SOURCE/f"{fmt}.json")
        check(source["adapter"]==r.t.digest(TIP),"cache control identity")
        other = r.read(ROOT/f"{fmt}.json")
        controls[fmt]["trace_changes"] = [i for i,(a,b) in enumerate(zip(source["bank"],other["bank"],strict=True))
                                        if a!=b]
    rows,_ = inputs()
    digest = identity(path)
    with (ROOT/"scores.tsv").open() as f:
        records = [v for v in csv.DictReader(f,delimiter="\t") if v["adapter"]==digest]
    diagnosis = diagnose(rows,records,candidate["bank"][:16])
    marks,extras,lines = batch(spec,samples) if run else unique(spec,samples)[0]
    groups = {}
    for name,start,end in (("training",0,16),("dev",16,144),("cal",144,272),("bank",272,441),("transfer",441,569)):
        def number(i):
            return ids[i-start] if name=="bank" else i-start
        def passed(k):
            return {number(i) for i in range(start,end) if marks[k][i]=="pass"}
        a,b = passed("source"),passed("compact")
        groups[name] = dict(total=end-start,before=len(a),after=len(b),lost=sorted(a-b),gained=sorted(b-a),
            changed=[number(i) for i in range(start,end) if lines["source"][i]!=lines["compact"][i]])
    result = dict(groups=groups,controls=controls,diagnosis=diagnosis,extras=extras,trace=r.t.digest(dest),
                  exact=sum(a==b for a,b in zip(*samples.values(),strict=True)))
    if run:
        save(ROOT/"report.json",result)
    check(r.read(ROOT/"report.json")==result,"verification disagreement")
    print(result["exact"],groups,controls,flush=True)


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    evaluate(sys.argv[1]=="run")
