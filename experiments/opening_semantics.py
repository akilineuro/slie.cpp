"""Classify each generated expression by the proven operation, independent of the request."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.opening_replay import compare
from experiments.opening_matched import OPS,NOUNS,Neutral,tasks,summarize,exp,read,trial
from experiments.mask_constants import prove


def classify(task,row):
    proofs = {label:prove(Neutral(task.name,task.left,task.right,symbol),row)["status"]
              for label,symbol in OPS.items()}
    matches = [k for k,v in proofs.items() if v=="correct"]
    if len(matches)>1:
        raise ValueError("inconsistent proofs")
    if matches:
        return matches[0]
    return "other" if set(proofs.values())=={"wrong"} else "unknown"


def response(rows):
    labels = {t.name:classify(t,rows[t.name]) for t in tasks()}
    result = {}
    for kind in ("mask","vector"):
        choices = [[labels[f"compute_{noun}__{kind}_{op}"] for op in OPS] for noun in NOUNS]
        constant = [r[0] for r in choices if len(set(r))==1 and r[0] in OPS]
        result[kind] = dict(constant=dict(Counter(constant)),
            correct_triples=sum(r==list(OPS) for r in choices),
            matrix={op:dict(Counter(r[i] for r in choices)) for i,op in enumerate(OPS)})
    return result


def analyze(out,backend):
    batch = tasks()
    saved = read(out,backend+"-matched")
    forced = read(out,backend+"-ceiling")
    stats = read(out,"raised")["stats"]
    if (saved["adapter"]!=stats["adapter_id"] or forced["adapter"]!=saved["adapter"]
            or saved["prompts"]!={t.name:t.prompt for t in batch}
            or set(saved["report"])!={"base","parent","child"}):
        raise ValueError("wrong matched set")
    report = {}
    for label,entry in saved["report"].items():
        trial.old.correct(entry["rows"],batch,entry["traces"])
        if summarize(entry["rows"])!=entry["summary"]:
            raise ValueError("stale summary")
        report[label] = response(entry["rows"])
    natural = saved["report"]["child"]["traces"]
    events = {n:r["forced"]["trace"] for n,r in forced["details"].items()}
    changes,details = compare(batch,natural,events,int(stats["refit_token"]))
    if changes!=forced["changes"] or details!=forced["details"]:
        raise ValueError("wrong intervention")
    report["forced"] = response({n:r["forced"] for n,r in details.items()})
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    report={b:analyze(args.out,b) for b in trial.old.BACKENDS}
    exp.save(args.out/"semantics.json",report)
    for b,arms in report.items():
        for arm,r in arms.items():
            print(b,arm,r)
