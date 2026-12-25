"""Reconstruct all fallback routes before using the independent signed-int scorer."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.fallback_tasks import ARMS
from experiments.fallback_trial import (BACKENDS, Index, assess, banks, exp, protocol, queries,
                                         read, request_retry, select, vocab)
from experiments.contract_probe import batch_encode
from experiments.audit_signed import check_trace
from experiments.wording_eval import status


def validate(entry,expected,encoded):
    names={q.name for q in expected}
    rows=entry["rows"]
    if (set(rows)!=names or set(entry["traces"])!=names or len(names)!=len(expected)
            or type(entry["elapsed_ns"]) is not int or entry["elapsed_ns"]<=0
            or type(entry["input_tokens"]) is not int
            or entry["input_tokens"]!=sum(len(encoded[q.prompt]) for q in expected)):
        raise ValueError("route, timing or prompt work changed")
    for name,r in rows.items():
        trace=entry["traces"][name]
        check_trace(r,trace)
        if (type(r["ended"]) is not bool or type(r["tokens"]) is not int
                or not 1<=r["tokens"]<=exp.LIMIT or trace[-1][2] not in (None,"stop","length")
                or (not r["ended"] and r["tokens"]!=exp.LIMIT)
                or (trace[-1][2]=="length" and r["tokens"]!=exp.LIMIT)):
            raise ValueError("incorrect termination")
    return rows


def recover(data,spec,backend,public,options,encoded):
    if (data["backend"]!=backend or data["model"]!=spec["model"] or data["adapter"]!=spec["adapter"]
            or data["release"] is not False or len(data["batches"])*12!=len(public)
            or type(data["peak_bytes"]) is not int or data["peak_bytes"]<=0):
        raise ValueError("incorrect trial identity")
    chosen={arm:{} for arm in ("base",*ARMS)}
    costs={k:Counter() for k in ("base","retrieval","adapter","second")}
    attempts={k:{} for k in costs}
    for i,b in enumerate(data["batches"]):
        batch=public[12*i:12*i+12]
        if type(b["route_ns"]) is not int or b["route_ns"]<=0:
            raise ValueError("invalid routing time")
        base=validate(b["base"],batch,encoded)
        failed=[q for q in batch if assess(q,base[q.name])=="fail"]
        demos=[options[q.name] for q in failed if options[q.name] is not None]
        retrieved=validate(b["retrieval"],demos,encoded)
        adapted=validate(b["adapter"],failed,encoded)
        remaining=[q for q in failed if q.name not in retrieved or assess(q,retrieved[q.name])!="pass"]
        second=validate(b["second"],remaining,encoded)
        for key,cost in costs.items():
            entry=b[key]
            attempts[key].update(entry["rows"])
            if entry["rows"]:
                cost.update(requests=len(entry["rows"]),inputs=entry["input_tokens"],
                            outputs=sum(r["tokens"] for r in entry["rows"].values()),ns=entry["elapsed_ns"])
        for q in batch:
            key=q.name
            original=base[key]
            chosen["base"][key]=original
            for arm,rows in (("retrieval",retrieved),("adapter",adapted),
                             ("cascade",second if key in second else retrieved)):
                chosen[arm][key]=select(q.left,q.right,q.cases,original,rows.get(key))
    return chosen,attempts,{k:dict(v) for k,v in costs.items()}


def grade(data,spec,backend,tasks,public,options,encoded):
    chosen,attempts,costs=recover(data,spec,backend,public,options,encoded)
    # Only this stage sees grading keys. No query label contributes to routing.
    keys=dict(zip((q.name for q in public),sum(tasks.values(),[]),strict=True))
    checks=Counter()
    for rows in attempts.values():
        for q in public:
            if q.name not in rows:
                continue
            row=rows[q.name]
            outcome=assess(q,row)
            checks[outcome]+=1
            expected={"pass":"correct","fail":"wrong"}.get(outcome)
            if expected and status(keys[q.name],row)["status"]!=expected:
                raise ValueError("independent verifier disagreement")
    report={}
    cursor=0
    for group,bank in tasks.items():
        part=public[cursor:cursor+len(bank)]
        cursor+=len(bank)
        groups={}
        for arm,answers in chosen.items():
            correct=[status(keys[q.name],answers[q.name])["status"]=="correct" for q in part]
            passed=[q.name for q,ok in zip(part,correct) if ok]
            changed=[q.name for q in part if answers[q.name]!=chosen["base"][q.name]]
            frozen=groups["base"]["passed"] if arm!="base" else passed
            groups[arm]=dict(correct=sum(correct),passed=passed,
                             triples=sum(all(correct[i:i+3]) for i in range(0,len(part),3)),
                             gained=sorted(set(passed)-set(frozen)),lost=sorted(set(frozen)-set(passed)),
                             incorrect_changes=sorted(set(changed)-set(passed)))
        groups["coverage"]=dict(Counter(assess(q,chosen["base"][q.name]) for q in part))
        report[group]=groups
    gates={arm:(all(not r[arm]["lost"] and not r[arm]["incorrect_changes"] for r in report.values())
                and all(report[group][arm][key]>report[group]["base"][key]
                        for group in ("exact","changed") for key in ("correct","triples"))) for arm in ARMS}
    return dict(groups=report,gates=gates,checks=dict(checks),costs=costs,peak_bytes=data["peak_bytes"],
                routing_ns=sum(b["route_ns"] for b in data["batches"]))


def judge(source,out,model,build):
    spec=protocol(source,model)
    if read(out,"protocol")!=spec:
        raise ValueError("changed protocol")
    tasks=banks()
    public=queries(tasks)
    index=Index(vocab.training())
    options={q.name:request_retry(q,index,spec["config"]) for q in public}
    encoded=batch_encode(build,model,[q.prompt for q in public+list(options.values()) if q])
    reports={b:grade(read(out,b),spec,b,tasks,public,options,encoded) for b in BACKENDS}
    return dict(backends=reports,gates={a:all(r["gates"][a] for r in reports.values()) for a in ARMS},
                release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("judge","audit"))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    a=parser.parse_args()
    report=judge(a.source,a.out,a.model,a.build)
    if a.action=="judge":
        exp.save(a.out/"results.json",report)
    elif read(a.out,"results")!=report:
        raise ValueError("judgment changed")
    for b,r in report["backends"].items():
        print(b,r["checks"],r["costs"])
        for name,g in r["groups"].items():
            print(name,g["coverage"],[(g[k]["correct"],g[k]["triples"]) for k in ("base",*ARMS)])
    print(report["gates"])
