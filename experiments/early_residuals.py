"""Recover actual remaining teacher errors for the next fit without fixed error counts."""
import csv
import json
import sys

from early_target import ROOT, SOURCE, fit, r, check
from pair_gap_eval import align, transfer
import pair_gap_fit as base


def classify(decisions,scores,bank):
    masks = [[] for _ in bank]
    first = []
    for k,((i,j,train,v),rec) in enumerate(zip(decisions,scores,strict=True)):
        check(0<=i<len(bank) and len(masks[i])==j and len(v)==v[0]+j+3,"teacher order")
        winner = int(rec["predicted"])
        rank = int(rec["rank"])
        correct = winner==v[-2]
        check(int(rec["row"])==k and int(rec["position"])==v[0]+j and
              int(rec["target"])==v[-2] and rank>=1 and (rank==1)==correct,"score alignment")
        check(train or correct,"lost protected decision")
        direct = [t[0] for t in bank[i]]
        if all(masks[i]):
            check(direct[:j]==v[1+v[0]:-2] and len(direct)>j and direct[j]==winner,"first divergence")
            if not correct:
                first.append([i,j])
        masks[i].append(correct)
    check(all(masks),"unscored answer")
    return dict(masks=masks,first=first,errors=sum(m.count(False) for m in masks),
                complete=sum(map(all,masks)))


def analyze(round2=False):
    original = r.read(SOURCE/"answers.json")
    spec = original["manifest"]["panel"]
    tasks = spec["tasks"][:16]
    prompts = fit.encode([spec["prefix"]+t[-1] for t in tasks])
    refs = [transfer.specification(t)[0].decode() for t in tasks]
    answers = fit.encode([v if i%2 else v.replace("[:","[0:",1) for i,v in enumerate(refs)])
    plan,body = base.build()
    base.validate(plan)
    decisions = align(body,prompts,answers)
    result = {}
    folders = [("full",SOURCE),("protected",ROOT)]
    if round2:
        folders.append(("accumulated",ROOT/"round2"))
    for name,folder in folders:
        saved = r.read(folder/"answers.json")
        child = folder/"child.slie"
        manifest = saved["manifest"]
        inputs = manifest["inputs"] if name=="full" else manifest
        check(inputs[str(child)]==r.t.digest(child),"trace identity")
        digest = child.read_bytes()[-32:].hex()
        with (folder/"scores.tsv").open() as f:
            records = [row for row in csv.DictReader(f,delimiter="\t") if row["adapter"]==digest]
        result[name] = classify(decisions,records,saved["bank"][:16])
    return result


if __name__=="__main__":
    check(sys.argv[1:] in ([],["--round2"]),"mode")
    print(json.dumps(analyze(bool(sys.argv[1:]))))
