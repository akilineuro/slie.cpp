"""Validate token work, routing, scores and end-to-end latency of the fixed rule."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.intent_stability import MODES,SPLITS,TASKS,OPS,payload,plan
from experiments.intent_order import template,ORDERS
from experiments.intent_eval import q,code_task,audit_answers
from experiments.analyze_intent import correct,changes


def route(mode,decisions):
    if any(k not in OPS for k in decisions):
        raise ValueError("invalid choice")
    if mode=="direct" and not decisions:
        return None
    if mode in ("base","fit") and len(decisions)==1:
        return decisions
    if mode in ("stable_base","stable_fit") and 2<=len(decisions)<=6:
        if len(set(decisions[:-1]))==1 and decisions[-1]!=decisions[0]:
            return None
        if len(decisions)==6 and len(set(decisions))==1:
            return decisions[0]
    raise ValueError("invalid decision count or late exit")


def lengths(cli,model):
    texts = set()
    for task in TASKS:
        texts.add(q.prompt(task))
        texts.update(q.prompt(code_task(task[1:4],op)) for op in OPS)
        texts.update(template(order)(task[4]) for order in ORDERS)
    ordered = sorted(texts)
    body = "".join(s.encode().hex()+"\n" for s in ordered)
    raw = subprocess.check_output([cli,"tokenize-batch",model],input=body,text=True,timeout=60)
    return {s:len(row.split()) for s,row in zip(ordered,raw.splitlines(),strict=True)}


def read(path,manifest,sizes):
    data = iter(path.read_text().splitlines())
    if next(data,None)!=manifest["digest"]:
        raise ValueError("wrong adapter")
    rows = {}
    outputs = {}
    for repeat in range(2):
        for index in (range(len(TASKS)) if not repeat else reversed(range(len(TASKS)))):
            task = TASKS[index]
            for j in range(len(MODES)):
                mode = MODES[(index+(j if not repeat else 4-j))%len(MODES)]
                line = next(data,"").split("\t")
                if len(line)!=9 or line[:3]!=[str(repeat),str(index),mode]:
                    raise ValueError("incomplete or reordered records")
                _,_,_,decisions,positions,first,end,ids,raw = line
                op = route(mode,decisions)
                started,finished = float(first),float(end)
                tokens = list(map(int,ids.split()))
                if not 0<started<=finished<math.inf or not 1<=len(tokens)<=16:
                    raise ValueError("invalid timing or response")
                text = q.prompt(task if op is None else code_task(task[1:4],op))
                expected = sizes[text]+len(tokens)-1+sum(sizes[template(o)(task[-1])] for o in ORDERS[:len(decisions)])
                if int(positions)!=expected:
                    raise ValueError("incorrect token accounting")
                if outputs.setdefault(text,(tokens,raw))!=(tokens,raw):
                    raise ValueError("writer produced different output for identical inputs")
                record = dict(first_ms=started,finish_ms=finished,generated=tokens,raw=raw,
                              positions=expected,decisions=decisions,op=op)
                if repeat and decisions!=rows[0,index,mode]["decisions"]:
                    raise ValueError("non-reproducible selection")
                rows[repeat,index,mode] = record
            for name in ("base","fit"):
                if rows[repeat,index,name]["decisions"]!=rows[repeat,index,"stable_"+name]["decisions"][0]:
                    raise ValueError("single selection and first vote differ")
    if next(data,None) is not None:
        raise ValueError("extra rows")
    return rows


def latency(samples):
    def p95(name):
        return sorted(row[name] for row in samples)[math.ceil(len(samples)*.95)-1]
    return dict(requests=len(samples),first_p95_ms=p95("first_ms"),completion_p95_ms=p95("finish_ms"),
                mean_positions=mean(r["positions"] for r in samples),
                selector_calls=mean(len(r["decisions"]) for r in samples),
                mean_ms=mean(r["finish_ms"] for r in samples))


def audit(build,model,source,out):
    manifest = plan(source)
    if manifest!=json.loads((out/"plan.json").read_text()) or payload()!=(out/"requests.tsv").read_text():
        raise ValueError("task or plan drift")
    cli = build/"slie"
    rows = read(out/"traces.tsv",manifest,lengths(cli,model))
    verified = audit_answers(cli,model,[rows])
    report = {}
    for mode in MODES:
        samples = [v for (_,_,k),v in rows.items() if k==mode]
        result = dict(timing=latency(samples))
        for name,indices in SPLITS.items():
            def hits(arm):
                return [correct(TASKS[i],rows[0,i,arm]) for i in indices]
            scores = hits(mode)
            chosen = [(TASKS[i],rows[0,i,mode]) for i in indices if rows[0,i,mode]["op"]]
            result[name] = dict(correct=sum(scores),routed=len(chosen),
                                selected=sum(t[0]==r["op"] for t,r in chosen),
                                joint=sum(t[0]==r["op"] and correct(t,r) for t,r in chosen),
                                vs_direct=changes(hits("direct"),scores),
                                vs_frozen=changes(hits("stable_base" if mode.startswith("stable") else "base"),scores))
        report[mode] = result
    for mode in ("stable_base","stable_fit"):
        r = report[mode]
        def passed(key):
            return (all(r[s][key]["losses"]==0 for s in SPLITS) and
                    all(r[s][key]["wins"]>0 for s in ("primary","confirmation")))
        r["checks"] = dict(replace_direct=passed("vs_direct"),
                           latency=r["timing"]["completion_p95_ms"]<=manifest["completion_p95_ms"])
        if mode=="stable_fit":
            r["checks"]["learning"]=passed("vs_frozen")
    return dict(verified=verified,results=report,release=False)


if __name__=="__main__":
    print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
