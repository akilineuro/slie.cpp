"""Compare held-out gains and losses separately, with no offsetting regressions."""
import json
import math
from pathlib import Path
import re
import sys

import return_replay as trial
from return_replay import ARMS, OLD, DIV, check, t
from audit_paired_constants import compare, controls, scores


def correct(text, expected):
    line, newline, _ = text.partition("\n")
    atom = line.strip(" \t")
    return bool(newline and line.startswith((" ", "\t")) and atom==str(expected))


def score(data, banks):
    result = {}
    for bank, cases in banks.items():
        hits = [correct(text, n) for text,(_,n) in zip(data[bank],cases,strict=True)]
        if bank=="transfer":
            result["familiar"]=[hit for i,hit in enumerate(hits) if i%4<2]
            result["novel"]=[hit for i,hit in enumerate(hits) if i%4>=2]
        else:
            result[bank]=hits
    result["code"],result["constants"]=controls(data["controls"])
    result["prose"],_=scores(data["prose"],t.PAIRS[1])
    return result


def decision(original, proposed):
    check(original.keys()==proposed.keys(),"missing bank")
    changes={k:compare(v,proposed[k]) for k,v in original.items()}
    reasons=[]
    if not changes["dev"][0]:
        reasons.append("no development gain")
    for bank in ("familiar","novel"):
        if not changes[bank][0]:
            reasons.append(f"no {bank} gain")
    reasons.extend(f"{bank} loss" for bank,(_,loss) in changes.items() if loss)
    return changes,reasons


def fit_check(arm, report, parent):
    check(report["parent_id"]==parent and re.fullmatch("[a-f0-9]{64}",report["adapter_id"])
          and report["adapter_id"]!=parent and 0<float(report["seconds"])<math.inf
          and 0<=float(report["training_nll"])<float(report["initial_nll"])<math.inf
          and 1<=int(report["steps"])<=20 and int(report["examples"])==(7 if arm=="plain" else 15)
          and int(report["targets"])==(75 if arm=="mixed" else 35),"invalid fit")
    if arm in ("distill","redirect"):
        check(int(report["distilled_targets"])==40 and 0<=float(report["mean_replay_kl"])<=0.02
              and int(report["replay_top1_changes"])==0,"distillation drift")
    if arm=="redirect":
        check(all(int(report[k])>=0 for k in ("kl_projections","margin_projections")), "missing redirection")


def prior_check(arm, data):
    prev=json.loads((OLD/("reader.json" if arm=="parent" else "repair.json")).read_text())
    more=json.loads((DIV/("reader.json" if arm=="parent" else "full.json")).read_text())
    check(all(data[k]==prev[k] for k in ("dev","controls","prose")) and data["replay"]==prev["reserve"][0]
          and data["retain"]==prev["reserve"][1]+prev["reserve"][2]+more["fresh"],"prior drift")


def audit(out):
    read=lambda name: json.loads((out/f"{name}.json").read_text())
    spec=trial.plan()
    check(read("plan")==json.loads(json.dumps(spec)), "plan changed")
    prompts=[q for bank in spec["banks"].values() for q,n in bank]
    check(len(set(prompts))==len(prompts)==104,"overlap or missing task")
    parent=spec["prior"]["inputs"]["inputs"]["adapters"][-1]
    for arm in ARMS:
        data=read(arm)
        fit=data["fit"]
        if fit==dict(rejected=True):
            check(arm in ("distill","redirect") and not (out/f"{arm}.slie").exists() and "answers" not in data,
                  "unverified rejection")
            print(arm,"no decreasing update")
            continue
        if arm=="parent":
            check(fit["adapter_id"]==parent,"parent drift")
        else:
            fit_check(arm,fit,parent)
            check((out/f"{arm}.slie").stat().st_size==fit["size"],"wrong artifact size")
        if arm in ("parent","plain"):
            prior_check(arm,data["answers"])
        result=score(data["answers"],spec["banks"])
        if arm=="parent":
            baseline=result
            check(sum(result["dev"])==1 and all(result["replay"]+result["retain"]),"split changed")
        changes,reasons=decision(baseline,result)
        print(arm, {k:[sum(v),*changes[k]] for k,v in result.items()},reasons if arm!="parent" else "")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
