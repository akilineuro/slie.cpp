"""Audit the matched two-witness trial from free-generation records."""
import ast
from collections import Counter
from experiments import multi_witness as prev

fit,old,crossed=prev.fit,prev.old,prev.crossed


def classify(t,row):
    if not row["ended"]:
        return "unfinished"
    line=row["line"].strip(" \t")
    if not line.isascii() or len(line)>256 or "#" in line:
        return "unsupported"
    try:
        expr=ast.parse(line,mode="eval").body
    except (SyntaxError,ValueError):
        return "unsupported"
    absolute=(isinstance(expr,ast.Call) and isinstance(expr.func,ast.Name) and expr.func.id=="abs"
              and not expr.keywords and len(expr.args)==1)
    if absolute:
        expr=expr.args[0]
    if not (isinstance(expr,ast.BinOp) and isinstance(expr.left,ast.Name) and isinstance(expr.right,ast.Name)
            and {expr.left.id,expr.right.id}=={t.left,t.right}):
        return "unsupported"
    if isinstance(expr.op,ast.Sub):
        if absolute:
            return "absolute"
        return "correct" if expr.left.id==t.left else "reversed"
    if isinstance(expr.op,ast.BitXor) and not absolute:
        return "xor"
    return "other_operator"


def inventory(tasks,entries):
    counts=Counter()
    for k,batch in tasks.items():
        entry=entries[k]
        prev.verify(batch,entry)
        for t in batch:
            if t.target=="-":
                row=entry["rows"][t.name]
                kind=classify(t,row)
                if (kind=="correct")!=row["ok"]:
                    raise ValueError("subtraction classification mismatch")
                counts[kind]+=1
    return dict(counts)


def successes(entry):
    return {name for name,row in entry["rows"].items() if row["ok"]}


def losses(candidate,others,previous=None):
    missing={}
    for k,v in candidate.items():
        before=set((previous or {}).get(k,[]))
        for arm in others:
            before.update(successes(arm[k]))
        lost=before-successes(v)
        if lost:
            missing[k]=sorted(lost)
    return missing


def historical(a,b):
    matched=fit.read(a.matched,b)["entries"]
    parent=old.parent_entries(a,b,fit.read(a.out,b))
    return matched["multi"],{**matched["varied"],**{"prior_"+k:v for k,v in parent.items()}}


def evaluate(a,b,heads,history,fresh,earlier,protocol):
    from experiments.wording_pair import probes
    data=fit.read(a.dest,b)
    entries=data["entries"]
    if data["heads"]!=heads or data["backend"]!=b or set(entries)!=set(heads):
        raise ValueError("trial identity mismatch")
    tests={}
    metrics={}
    for arm,record in entries.items():
        expected=set(fresh)
        if arm in ("diverse","control"):
            expected.add("variants")
        if arm=="diverse":
            expected.update("history_"+k for k in history)
        if set(record)!=expected:
            raise ValueError("panel mismatch")
        tests[arm]={k:record[k] for k in fresh}
        scores=crossed.scores(tests[arm],fresh)
        for k,batch in fresh.items():
            scores[k]["subtraction"]=prev.verify(batch,record[k])
        metrics[arm]=dict(scores=scores,subtraction=inventory(fresh,tests[arm]))
    transfer=prev.transfer_gains(dict(multi=metrics["diverse"]["scores"],single=metrics["control"]["scores"]))
    baseline,parent=historical(a,b)
    current={k:entries["diverse"]["history_"+k] for k in history}
    prior_scores=crossed.scores({k:v for k,v in current.items() if k!="probe"},
                                {k:v for k,v in history.items() if k!="probe"})
    inventory(history,current)
    variants={**fit.read(a.dest,b+"_probe")["entries"],
              **{arm:entries[arm]["variants"] for arm in ("control","diverse")}}
    discovery={arm:inventory({"variants":probes()},{"variants":entry}) for arm,entry in variants.items()}
    repairs=(protocol["repairs"][0] in prior_scores["prior_old_math"]["passed"]
             and protocol["repairs"][1] in successes(variants["diverse"]))
    lost=dict(historical=losses(current,[baseline,parent],earlier["lost"]),
              fresh=losses(tests["diverse"],[tests[k] for k in ("base","varied","control")]),
              discovery=losses({"variants":variants["diverse"]},
                               [{"variants":variants[k]} for k in ("base","varied","control")]))
    return dict(passed=repairs and all(transfer.values()) and not any(lost.values()),
                repairs=repairs,transfer=transfer,lost=lost,metrics=metrics,discovery=discovery,
                fresh={k:prev.delta(tests[k],tests["diverse"]) for k in ("base","varied","control")},
                historical=dict(control=prev.delta(baseline,current),parent=prev.delta(parent,current)),
                variants=prev.delta({"variants":variants["control"]},{"variants":variants["diverse"]}))


def judge(a,heads,history,fresh,prior,protocol):
    reports={b:evaluate(a,b,heads,history,fresh,prior["devices"][b],protocol) for b in fit.BACKENDS}
    return dict(devices=reports,passed=all(r["passed"] for r in reports.values()),release=False)
