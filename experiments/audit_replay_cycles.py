"""Validate lineage, task bindings, held-out changes and cumulative losses."""
from pathlib import Path
import json
import math
import re
import sys

import replay_cycles as trial
from replay_cycles import check, t, c, SEEDS
from audit_paired_constants import compare, scores, controls
from audit_replay_confirmation import verify
from audit_return_replay import correct

TESTS=("transfer","confirm","fresh")


def outcomes(data,banks):
    check(set(data)==set(banks)|{"controls","prose"},"incomplete answers")
    flags={}
    for k,tasks in banks.items():
        hits=[]
        for (prompt,n),text in zip(tasks,data[k],strict=True):
            context,question=prompt.split("def ",1)
            names=re.findall(r"^([A-Z_]+) = [0-9]+$",context,re.M)
            key,=[name for name in names if name in question]
            check(f"{key} = {n}" in context.splitlines(),"wrong task binding")
            passed=correct(text,n)
            check(passed==verify(prompt,text,key,n),"independent scorer mismatch")
            hits.append(passed)
        if k in TESTS:
            for j,label in enumerate(("familiar","novel")):
                flags[k+"_"+label]=[x for i,x in enumerate(hits) if i%4//2==j]
        else:
            flags[k]=hits
    flags["code"],flags["numbers"]=controls(data["controls"])
    flags["prose"],_=scores(data["prose"],t.PAIRS[1])
    return flags


def change(old,new,stage):
    check(old.keys()==new.keys() and stage in (1,2),"incompatible comparison")
    delta={k:compare(old[k],v) for k,v in new.items()}
    required=["dev" if stage==1 else "second","fresh_familiar","fresh_novel"]
    return dict(changes=delta,losses=sum(v[1] for v in delta.values()),
                missing=[k for k in required if not delta[k][0]])


def validate_fit(report,parent,repairs,replay):
    check(report["parent_id"]==parent and report["adapter_id"]!=parent
          and 0<=float(report["training_nll"])<float(report["initial_nll"])<math.inf
          and 1<=int(report["steps"])<=20 and int(report["examples"])==repairs+replay
          and int(report["targets"])==5*repairs, "bad ancestry or training counts")
    if replay:
        check(int(report["distilled_targets"])==5*replay and int(report["replay_top1_changes"])==0
              and 0<=float(report["mean_replay_kl"])<=0.02
              and all(int(report[k])>=0 for k in ("margin_projections","kl_projections")),
              "replay drift")


def artifact(directory,stage):
    return directory/("cycle-1.slie" if stage==0 else f"update-{stage}/redirect.slie")


def audit(root,seed):
    directory=root/str(seed)
    read=lambda k:json.loads((directory/f"{k}.json").read_text())
    plan=trial.plan()
    check(read("plan")==json.loads(json.dumps(plan)),"inputs changed")
    banks=plan["banks"]
    prompts=[q for tasks in banks.values() for q,n in tasks]
    check(len(prompts)==len(set(prompts))==208,"overlap")
    if seed==42:
        parent=json.loads((trial.REFERENCE/"parent.json").read_text())["fit"]["parent_id"]
    else:
        init=read("root")
        check(int(init["seed"])==seed,"incorrect seed")
        validate_fit(init,c.BASE,4,0)
        parent=init["adapter_id"]
        check((directory/"cycle-0.slie").read_bytes()[-32:].hex()==parent,"wrong root")
    reports=[]
    for stage in range(3):
        path=artifact(directory,stage)
        if stage:
            repairs=prior["dev" if stage==1 else "second"].count(False)
            replay=sum(prior["replay"])+(sum(prior["dev"]) if stage==2 else 0)
            if not path.exists():
                reason="no improvement" if repairs and replay else "empty split"
                check(read("stop")==dict(stage=stage-1,reason=reason),"missing stage")
                break
        else:
            repairs,replay=8,0
        row=read(stage)
        fit=row["fit"]
        check(row["stage"]==stage and row["seed"]==seed and t.digest(path)==row["digest"]
              and path.read_bytes()[-32:].hex()==fit["adapter_id"],"artifact mismatch")
        validate_fit(fit,parent,repairs,replay)
        if seed==42 and stage<2:
            ref=json.loads((trial.REFERENCE/("parent.json","redirect.json")[stage]).read_text())
            check(fit==ref["fit"] and all(row["answers"][k]==v for k,v in ref["answers"].items()),
                  "prior trial drift")
        parent=fit["adapter_id"]
        current=outcomes(row["answers"],banks)
        result=dict(seed=seed,stage=stage,hits={k:sum(v) for k,v in current.items()})
        if stage:
            result.update(repairs=repairs,replay=replay,step=change(prior,current,stage),
                          cumulative=change(initial,current,stage))
        else:
            initial=current
        prior=current
        reports.append(result)
    return reports


if __name__=="__main__":
    for seed in SEEDS:
        for record in audit(Path(sys.argv[1]),seed):
            print(json.dumps(record))
