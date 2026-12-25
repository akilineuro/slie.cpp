"""Refit the synthetic mixed replay pair and measure the 15 original decisions."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_down_qualification import audit_mixed
from experiments.down_mixed import DEVELOPMENT, NESTED, NESTED_IDS, paired, plan, q


def parse_details(output,first,expected):
    lines = output.splitlines()
    if (len(lines)!=len(expected)+5 or lines[0]!="position\ttarget\tpredicted\tnll"):
        raise ValueError("incomplete score details")
    rows = []
    for i,t in enumerate(expected):
        position,target,predicted,loss = lines[i+1].split("\t")
        if (int(position)!=first+i or int(target)!=t or not 0<=int(predicted)<2**32
                or not 0<=float(loss)<math.inf):
            raise ValueError("invalid score detail")
        rows.append((int(predicted),float(loss)))
    summary = dict(line.split("\t") for line in lines[-4:])
    if (int(summary["targets"])!=len(rows)
            or int(summary["correct"])!=sum(r[0]==t for r,t in zip(rows,expected,strict=True))
            or not math.isclose(float(summary["mean_nll"]),math.fsum(r[1] for r in rows)/len(rows),
                                rel_tol=1e-10,abs_tol=1e-10)):
        raise ValueError("inconsistent score summary")
    return rows


def check(build,model,run):
    data = {name:json.loads((run/(name+".json")).read_text()) for name in ("simple","mixed")}
    audit_mixed(*data.values())
    cli = build/"slie"
    ids = q.encode(cli,model,DEVELOPMENT)
    p = q.prompt(NESTED)
    raw = bytes.fromhex(data["mixed"]["before"][p]["raw"])
    pieces = subprocess.check_output([cli,"token-pieces",model,*map(str,NESTED_IDS)],text=True,timeout=30)
    content = bytearray()
    for token,line in zip(NESTED_IDS,pieces.splitlines(),strict=True):
        idx,stop,hex_bytes = line.split("\t")
        if int(idx)!=token or stop!="0":
            raise ValueError("wrong token or stop ID")
        content.extend(bytes.fromhex(hex_bytes))
    if content!=raw:
        raise ValueError("token bytes disagree")

    def detail(path=None):
        extra = ["--final-down",path] if path else []
        command = [cli,"score",model,"--details","--from",str(len(ids[p])),*extra]
        output = subprocess.check_output(command,input=p+raw.decode(),text=True,timeout=60)
        return parse_details(output,len(ids[p]),NESTED_IDS)

    base = detail()
    if [r[0] for r in base]!=NESTED_IDS:
        raise ValueError("teacher forcing disagrees with baseline generation")
    deadline = time.time()+900

    def record(t,first,end,replay):
        return q.Repair(q.SCOPE,deadline,first,ids[q.prompt(t)+q.canonical(t)][:end],
                        True,True,True,True,replay_only=replay)

    report = {}
    with tempfile.TemporaryDirectory() as tmp, q.Engine(model,slots=512,concurrency=4,q8=False) as engine:
        for name,records,guards in plan(ids,record):
            sample = data[name]
            if name=="mixed":
                guards = guards+[paired.observed_guard(NESTED,ids,sample["before"],sample["repeat"],deadline)]
            d = q.Deployment(engine,q.SCOPE,mode="manual")
            candidate = d.fit_final_down(build/"slie-fit-down",model,Path(tmp)/(name+".slie"),
                [d.collect(r) for r in records],replay_keys=[d.collect(r) for r in guards],requested=True,compact=True)
            if candidate.digest!=sample["evidence"]["digest"] or candidate.parent!=q.BASE:
                raise ValueError("candidate mismatch")
            after = detail(candidate.path)
            changes = [i for i,(a,b) in enumerate(zip(base,after,strict=True)) if a[0]!=b[0]]
            drift = max(abs(a[1]-b[1]) for a,b in zip(base,after,strict=True))
            report[name] = dict(changed_positions=changes,max_abs_nll_delta=drift,
                                generated_equal=sample["after"][p]["generated"]==NESTED_IDS)
    print(json.dumps(report,indent=2))
    if report["mixed"]["changed_positions"] or not report["mixed"]["generated_equal"]:
        raise ValueError("protected sequence changed")


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
