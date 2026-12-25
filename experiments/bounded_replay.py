"""Matched second-step experiment with bounded and exhaustive rehearsal."""
import json
from pathlib import Path
import re
import subprocess
import sys

import replay_blind as prior
from replay_cycles import SEEDS, MODEL, BUILD, check, t, c, correct, rr
from audit_replay_cycles import trial, validate_fit

ROOT=Path("runs/replay-cycles-01")
SOURCE=Path("runs/sibling-replay-01")
BLIND=Path("runs/replay-blind-01")
LIMIT=16
ARMS=("bounded","all")
KEYS=("QUEUE_DEPTH","QUEUE_LENGTH")
FORMS=(*rr.FORMS[:2],
       "def saved_config():\n    # Provide the decimal integer literal for {key}.\n    return",
       "def restore():\n    \"\"\"Return a numeric literal containing the value of {key}.\"\"\"\n    return")
PAIRS=((294,783),(4318,8692),(783,294))


def select(data,limit):
    banks=trial.tasks()
    repairs=[]
    retained=[]
    older=[]
    for name in ("second","dev","replay"):
        for i,((prompt,value),answer) in enumerate(zip(banks[name],data[name],strict=True)):
            item=(name,i,prompt,f" {value}\n")
            if correct(answer,value):
                (older if name=="replay" else retained).append(item)
            elif name=="second":
                repairs.append(item)
    check(repairs and len(retained)<=limit,"empty repair or insufficient budget for development")
    count=min(limit-len(retained),len(older))
    # Spread remaining slots across the original ordered replay bank.
    retained.extend(older[(2*i+1)*len(older)//(2*count)] for i in range(count))
    check(retained and len(retained)<=limit,"empty replay")
    return repairs,retained


def plan(seed,arm):
    check(seed in SEEDS and arm in ARMS,"unknown trial")
    base=prior.plan(ROOT,SOURCE)
    check(json.loads((BLIND/"plan.json").read_text())==json.loads(json.dumps(base)),"prior drift")
    first=json.loads((SOURCE/str(seed)/"result.json").read_text())
    cap=LIMIT if arm=="bounded" else 24
    repairs,rows=select(first["answers"],cap)
    tasks=list(rr.transfer(KEYS,PAIRS,FORMS))
    seen={q for bank in trial.tasks().values() for q,n in bank}|set(dict(base["tasks"]))
    check(len(set(dict(tasks))-seen)==48,"new task overlap")
    return dict(driver=t.digest(__file__),prior=base,seed=seed,arm=arm,cap=cap,repairs=repairs,replay=rows,
                tasks=tasks,epochs=20,source=trial.plan(),blind=t.digest(BLIND/f"{seed}.json"))


def encode(spec):
    examples=spec["repairs"]+spec["replay"]
    raw="".join(s.encode().hex()+"\n" for _,_,q,a in examples for s in (q,q+a))
    lines=subprocess.check_output([BUILD/"slie","tokenize-batch",MODEL],input=raw,text=True,timeout=60)
    tokens=[list(map(int,x.split())) for x in lines.splitlines()]
    check(len(tokens)==2*len(examples),"token count mismatch")
    rows=[]
    for prefix,full in zip(tokens[::2],tokens[1::2],strict=True):
        check(prefix and full[:len(prefix)]==prefix and len(full)==len(prefix)+5<=64,"token bounds")
        rows.append([len(prefix),*full])
    return rows


def fit(folder,spec,parent):
    rows=encode(spec)
    payload="".join(" ".join(map(str,row))+"\n" for row in rows)
    path=folder/"child.slie"
    cmd=["/usr/bin/time","-l",BUILD/"slie-fit",MODEL,path,"--parent",parent,"--epochs","20",
         "--distill-last",str(len(spec["replay"])),"--redirect"]
    result=subprocess.run(cmd,input=payload,text=True,capture_output=True,timeout=600)
    (folder/"memory.log").write_text(result.stderr)
    if result.returncode:
        check("no training improvement" in result.stderr and not path.exists(),result.stderr)
        return None
    return dict(line.split("\t",1) for line in result.stdout.splitlines())


def generate(engine,path,fit,tasks):
    slot=engine._stage(path,fit["adapter_id"],fit["parent_id"])
    try:
        queries=[q for q,n in tasks]
        return [a for i in range(0,len(tasks),24) for a in c.measure(engine,slot,queries[i:i+24])]
    finally:
        check(engine._retire(slot),"retire")


def run(out,seed,arm):
    folder=out/str(seed)/arm
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    spec=plan(seed,arm)
    (folder/"plan.json").write_text(json.dumps(spec))
    first=json.loads((SOURCE/str(seed)/"result.json").read_text())
    parent=SOURCE/str(seed)/"redirect.slie"
    check(t.digest(parent)==first["digest"],"parent drift")
    report=fit(folder,spec,parent)
    if not report:
        print("no update",flush=True)
        return
    path=folder/"child.slie"
    validate_fit(report,first["fit"]["adapter_id"],len(spec["repairs"]),len(spec["replay"]))
    print(seed,arm,len(spec["repairs"]),len(spec["replay"]),report["steps"],flush=True)
    with c.Engine(MODEL,backend="metal",slots=2048,concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"),"library mismatch")
        old=generate(engine,parent,first["fit"],spec["tasks"])
        new=generate(engine,path,report,spec["tasks"])
        blind=generate(engine,path,report,spec["prior"]["tasks"])
        answers=trial.evaluate(engine,path,report)
        record=dict(fit=report,digest=t.digest(path),before=old,after=new,blind=blind,answers=answers)
        (folder/"result.json").write_text(json.dumps(record,allow_nan=False))


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
