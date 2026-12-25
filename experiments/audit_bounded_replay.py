"""Verify the actual replay split, memory measurements and per-case changes."""
import json
from pathlib import Path
import re
import sys

import bounded_replay as b
from bounded_replay import check, t, trial, validate_fit, SOURCE, BLIND
from audit_replay_cycles import outcomes
from audit_paired_constants import compare
from audit_replay_confirmation import verify


def memory(log):
    values=[]
    for metric in ("maximum resident set size","peak memory footprint"):
        match,=re.findall(r"^\s*([0-9]+)\s+"+metric+r"\s*$",log,re.M)
        check(int(match)>0,"invalid memory")
        values.append(int(match))
    return values


def extra(tasks,answers):
    result=[]
    for (q,n),answer in zip(tasks,answers,strict=True):
        names=re.findall(r"^([A-Z_]+) = [0-9]+$",q,re.M)
        key,=[k for k in names if k in q.split("def ",1)[1]]
        hit=verify(q,answer,key,n)
        check(hit==b.correct(answer,n),"verifier disagreement")
        result.append(hit)
    return result


def audit(root,seed,arm):
    folder=root/str(seed)/arm
    spec=b.plan(seed,arm)
    check(json.loads((folder/"plan.json").read_text())==json.loads(json.dumps(spec)),"plan mismatch")
    parent=json.loads((SOURCE/str(seed)/"result.json").read_text())
    before=outcomes(parent["answers"],spec["source"]["banks"])
    repairs=spec["repairs"]
    replay=spec["replay"]
    labels={(name,i) for name,i,*_ in replay}
    required={(name,i) for name in ("dev","second") for i,ok in enumerate(before[name]) if ok}
    check(required<=labels and len(labels)==len(replay)==min(spec["cap"],len(required)+sum(before["replay"]))
          and all(name in ("dev","second","replay") and before[name][i] for name,i in labels),
          "invalid replay selection")
    check([(name,i) for name,i,*_ in repairs]==[("second",i) for i,ok in enumerate(before["second"]) if not ok],
          "wrong correction targets")
    rows=b.encode(spec)
    tokens=sum(len(row)-1 for row in rows[len(repairs):])
    check(tokens<=64*spec["cap"],"token cap")
    raw=(folder/"memory.log").read_text()
    rss,footprint=memory(raw)
    out=dict(seed=seed,arm=arm,examples=len(replay),tokens=tokens,rss=rss,footprint=footprint)
    if not (folder/"result.json").exists():
        check("no training improvement" in raw and not (folder/"child.slie").exists(),"missing result")
        return dict(out,rejected=True),None
    record=json.loads((folder/"result.json").read_text())
    path=folder/"child.slie"
    fit=record["fit"]
    validate_fit(fit,parent["fit"]["adapter_id"],len(repairs),len(replay))
    check(record["digest"]==t.digest(path) and path.read_bytes()[-32:].hex()==fit["adapter_id"],"child drift")
    after=outcomes(record["answers"],spec["source"]["banks"])
    before["blind"]=extra(spec["prior"]["tasks"],json.loads((BLIND/f"{seed}.json").read_text())["siblings"])
    after["blind"]=extra(spec["prior"]["tasks"],record["blind"])
    before["new"]=extra(spec["tasks"],record["before"])
    after["new"]=extra(spec["tasks"],record["after"])
    changes={k:compare(v,after[k]) for k,v in before.items()}
    return dict(out,changes=changes,losses=sum(v[1] for v in changes.values()),
                new=[sum(before["new"]),sum(after["new"])],second=[sum(before["second"]),sum(after["second"])]),record["before"]


if __name__=="__main__":
    for seed in b.SEEDS:
        references=[]
        for arm in b.ARMS:
            result,ref=audit(Path(sys.argv[1]),seed,arm)
            if ref is not None:
                references.append(ref)
            print(json.dumps(result),flush=True)
        check(all(r==references[0] for r in references),"unmatched parents")
