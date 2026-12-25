"""Replay the complete prior success union and independently classify signed answers."""
from experiments import wording_decision as decision

prev,fit,crossed=decision.prev,decision.fit,decision.crossed


def prior_losses(lost):
    return {**{"history_"+k:v for k,v in lost["historical"].items()},
            **lost["fresh"],**lost["discovery"]}


def score(tasks,entries):
    errors=decision.inventory(tasks,entries)
    triples={k:v for k,v in tasks.items() if k not in ("history_probe","variants")}
    scores=crossed.scores({k:entries[k] for k in triples},triples)
    for k,batch in triples.items():
        scores[k]["subtraction"]=prev.verify(batch,entries[k])
    return dict(scores=scores,subtraction=errors)


def previous_records(a,b):
    last=fit.read(a.pair,b)["entries"]
    control,parent=decision.historical(a,b)
    def complete(earlier,recent,variants):
        return {**{"history_"+k:v for k,v in earlier.items()},**recent,"variants":variants}
    return dict(control=complete(control,last["control"],last["control"]["variants"]),
                parent=complete(parent,last["varied"],fit.read(a.pair,b+"_probe")["entries"]["varied"]),
                diverse=last["diverse"])


def transfer_gate(metrics):
    return {arm:prev.transfer_gains(dict(multi=metrics["triple"]["scores"],single=metrics[arm]["scores"]))
            for arm in ("control","diverse")}


def evaluate(a,b,heads,history,fresh,prior,spec):
    data=fit.read(a.dest,b)
    entries=data["entries"]
    if data["heads"]!=heads or data["backend"]!=b or entries.keys()!=heads.keys():
        raise ValueError("trial mismatch")
    tests={}
    metrics={}
    for arm,record in entries.items():
        expected=set(fresh)
        if arm=="triple":
            expected.update("past_"+k for k in history)
        if record.keys()!=expected:
            raise ValueError("panel coverage")
        tests[arm]={k:record[k] for k in fresh}
        metrics[arm]=score(fresh,tests[arm])
    current={k:entries["triple"]["past_"+k] for k in history}
    baseline=previous_records(a,b)
    diagnostics=score(history,current)
    if any(v.keys()!=current.keys() for v in baseline.values()):
        raise ValueError("unmatched prior tasks")
    historical={arm:prev.delta(record,current) for arm,record in baseline.items()}
    transfer=transfer_gate(metrics)
    fresh_delta={arm:prev.delta(record,tests["triple"]) for arm,record in tests.items() if arm!="triple"}
    lost=dict(historical=decision.losses(current,baseline.values(),prior_losses(prior["lost"])),
              fresh=decision.losses(tests["triple"],[tests[k] for k in fresh_delta]))
    recovered={n:n in decision.successes(current[k]) for n,k in zip(spec["repairs"],
                ("history_prior_old_math","history_probe","variants"),strict=True)}
    formerly_lost=set(prior["historical"]["control"]["losses"])
    restored=sorted(formerly_lost-set(historical["control"]["losses"]))
    passed=all(recovered.values()) and not any(lost.values()) and all(all(v.values()) for v in transfer.values())
    return dict(passed=passed,repaired=recovered,restored=restored,lost=lost,transfer=transfer,
                metrics=metrics,fresh=fresh_delta,historical=historical,diagnostics=diagnostics)


def judge(a,heads,history,fresh,earlier,spec):
    reports={b:evaluate(a,b,heads,history,fresh,earlier["devices"][b],spec) for b in fit.BACKENDS}
    return dict(devices=reports,passed=all(r["passed"] for r in reports.values()),release=False)
