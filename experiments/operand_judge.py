"""Independent free-generation decision for the joint operand and operator repair."""
import argparse
from experiments import triple_decision as prior, token_traces

fit,prev,decision=prior.fit,prior.prev,prior.decision


def transfer(scores):
    # Improvement is required for changed right operands. A perfect comparator
    # must be matched. If neither comparison has headroom the trial is inconclusive.
    result={}
    for arm in ("base","triple"):
        checks={}
        gained=False
        for k in ("operands","both"):
            def pair(head):
                cell=scores[head]["scores"][k]
                return len(cell["subtraction"]),cell["triples"]
            before,after=pair(arm),pair("order")
            checks[k]=all(y==8 if x==8 else y>x for x,y in zip(before,after))
            gained |= all(y>x for x,y in zip(before,after))
        result[arm]=dict(**checks,strict_gain=gained)
    return result


def collect(a,b,tasks,fresh,heads):
    entries={}
    for arm in ("base","triple","order"):
        args=argparse.Namespace(**{**vars(a),"dest":a.triple if arm=="triple" else a.dest})
        groups=dict(fresh)
        if arm=="order":
            groups.update({"past_"+k:v for k,v in tasks.items()})
        entries[arm]=prev.collect(args,b,"base" if arm=="base" else "multi",heads[arm],
                                  heads["varied"] if arm!="base" else fit.exp.BASE,groups)
        print(b,arm,"completed",flush=True)
    fit.exp.save(a.dest/(b+".json"),dict(backend=b,heads=heads,entries=entries))


def replay(tasks,entry):
    return {k:entry[k.removeprefix("recent_") if k.startswith("recent_") else "past_"+k]
            for k in tasks}


def evaluate(a,b,spec,tasks,fresh,previous,heads):
    data=fit.read(a.dest,b)
    entries=data["entries"]
    if data["heads"]!=heads or data["backend"]!=b or set(entries)!={"base","triple","order"}:
        raise ValueError("arm mismatch")
    token_traces.audit(a.build/"slie",a.model,entries,fit.exp.LIMIT)
    outputs={}
    for arm,entry in entries.items():
        expected=set(fresh)
        if arm=="order":
            expected.update("past_"+k for k in tasks)
        if entry.keys()!=expected:
            raise ValueError("coverage mismatch")
        outputs[arm]={k:entry[k] for k in fresh}
    current={k:entries["order"]["past_"+k] for k in tasks}
    # The previous union is exactly the prior candidate's successes plus
    # the successes it lost, including the older discovery panels.
    reference=replay(tasks,fit.read(a.triple,b)["entries"]["triple"])
    previous_lost=previous["devices"][b]["lost"]
    prior_lost={**previous_lost["historical"],
                **{"recent_"+k:v for k,v in previous_lost["fresh"].items()}}
    historical=prior.score(tasks,current)
    lost=decision.losses(current,[reference],prior_lost)
    fresh_lost=decision.losses(outputs["order"],[outputs["base"],outputs["triple"]])
    scores={arm:prior.score(fresh,entry) for arm,entry in outputs.items()}
    gains=transfer(scores)
    if any(sum(name in e["rows"] for e in current.values())!=1 for name in spec["repairs"]):
        raise ValueError("ambiguous repair name")
    passed_names=set().union(*(decision.successes(e) for e in current.values()))
    missed=sorted(set(spec["repairs"])-passed_names)
    passed=not (lost or fresh_lost or missed) and all(all(v.values()) for v in gains.values())
    return dict(passed=passed,unrepaired=missed,lost=dict(historical=lost,fresh=fresh_lost),
                transfer=gains,metrics=scores,history=historical,
                delta=prev.delta(reference,current),
                fresh={k:prev.delta(outputs[k],outputs["order"]) for k in ("base","triple")})


def execute(a,spec,tasks,fresh,previous,heads):
    if a.action in (*fit.BACKENDS,"run"):
        for b in fit.BACKENDS if a.action=="run" else [a.action]:
            collect(a,b,tasks,fresh,heads)
    if a.action in ("run","judge","audit","verify"):
        reports={b:evaluate(a,b,spec,tasks,fresh,previous,heads) for b in fit.BACKENDS}
        result=dict(devices=reports,release=False,passed=all(r["passed"] for r in reports.values()))
        if a.action in ("audit","verify"):
            if result!=fit.read(a.dest,"results"):
                raise ValueError("decision changed")
        else:
            fit.exp.save(a.dest/"results.json",result)
        print("pass",result["passed"],flush=True)
