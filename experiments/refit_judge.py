"""Evaluate complete replay coverage, including successes predating the immediate parent."""
from experiments import operand_judge, operand_ablation, operator_refit as op

fit,order,prev=op.fit,op.order,op.prev
decision=order.prior.decision


def transfer(scores):
    return operand_judge.transfer(dict(base=scores["base"],triple=scores["order"],order=scores["refit"]))


def historical_losses(previous):
    return {**{"past_"+k:v for k,v in previous["historical"].items()},**previous["fresh"]}


def evaluate(a,b,heads,old,fresh):
    data=fit.read(a.dest,b)
    entries=data["entries"]
    if data["backend"]!=b or data["heads"]!=heads or set(entries)!={"refit","base","order"}:
        raise ValueError("wrong comparison identity")
    op.token_traces.audit(a.build/"slie",a.model,entries,fit.exp.LIMIT)
    outputs={}
    for arm,groups in entries.items():
        expected=set(fresh)
        if arm=="refit":
            expected.update("old_"+k for k in old)
        if groups.keys()!=expected:
            raise ValueError("incomplete evaluation")
        outputs[arm]={k:groups[k] for k in fresh}
    current={k:entries["refit"]["old_"+k] for k in old}
    inventory=decision.inventory(old,current)
    triples={k:v for k,v in old.items() if k not in ("past_variants","past_history_probe")}
    order.crossed.scores({k:current[k] for k in triples},triples)
    swap=fit.read(a.ablation,b)
    if (swap["backend"]!=b or swap["protocol"]["on"]!=heads["order"]
            or swap["protocol"]["tests"]!={k:[vars(t) for t in batch] for k,batch in operand_ablation.cases().items()}):
        raise ValueError("unmatched reversal controls")
    op.token_traces.audit(a.build/"slie",a.model,swap["entries"],fit.exp.LIMIT)
    if operand_ablation.verify(swap,swap["protocol"],operand_ablation.cases())!=fit.read(a.ablation,"results")[b]:
        raise ValueError("changed ablation")
    before=fit.read(a.source,b)["entries"]["order"]
    reference={**before,**{"swap_"+k:v for k,v in swap["entries"]["on"].items()}}
    disabled={**before,**{"swap_"+k:v for k,v in swap["entries"]["off"].items()}}
    previous=fit.read(a.source,"results")["devices"][b]["lost"]
    lost=historical_losses(previous)
    if not lost.keys()<=current.keys():
        raise ValueError("unknown historical group")
    losses=dict(historical=decision.losses(current,[reference,disabled],lost),
                fresh=decision.losses(outputs["refit"],[outputs["order"],outputs["base"]]))
    repairs={t.name:t.name in decision.successes(current[group])
             for group,batch in op.groups().items() for t in batch if t.name in op.CASES}
    if repairs.keys()!=op.CASES.keys():
        raise ValueError("repair coverage")
    scores={k:order.prior.score(fresh,v) for k,v in outputs.items()}
    gates=transfer(scores)
    passed=all(repairs.values()) and not any(losses.values()) and all(all(v.values()) for v in gates.values())
    return dict(passed=passed,repairs=repairs,lost=losses,transfer={"base":gates["base"],"order":gates["triple"]},
                historical=prev.delta(reference,current),inventory=inventory,scores=scores,
                fresh={k:prev.delta(outputs[k],outputs["refit"]) for k in ("base","order")})


def judge(a,heads,old,fresh):
    reports={b:evaluate(a,b,heads,old,fresh) for b in fit.BACKENDS}
    result=dict(devices=reports,passed=all(r["passed"] for r in reports.values()),release=False)
    if a.action in ("audit","verify"):
        if result!=fit.read(a.dest,"results"):
            raise ValueError("refit decision mismatch")
    else:
        fit.exp.save(a.dest/"results.json",result)
    print("pass",result["passed"],flush=True)
