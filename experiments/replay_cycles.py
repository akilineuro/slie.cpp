"""Repeat the offline learning protocol across seeds and two sequential repairs."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import return_replay as rr
from return_replay import t, c, MODEL, BUILD, check
from audit_return_replay import correct
import replay_confirmation as conf

REFERENCE = Path("runs/return-replay-01")
SEEDS = (42, 17, 83)
FORMS = (*rr.FORMS[:2],
         "def record_value():\n    # Insert a decimal integer literal for {key}.\n    return",
         "def default_value():\n    \"\"\"Return the literal integer assigned to {key}.\"\"\"\n    return")


def tasks():
    return dict(**rr.banks(),
        second=list(rr.transfer(("COLUMN_DEPTH","ENTRY_WIDTH"),((926, 574),),rr.FORMS[:2])),
        confirm=list(rr.transfer(conf.KEYS,conf.PAIRS,conf.FORMS)),
        fresh=list(rr.transfer(("CHUNK_LIMIT","CHUNK_WIDTH"),((438, 975),(6214,3078),(975,438)),FORMS)))


def plan():
    paths=[__file__,conf.__file__,Path(__file__).with_name("audit_return_replay.py")]
    paths.extend(REFERENCE/name for name in ("parent.json","redirect.json","cycle-1.slie","redirect.slie"))
    return dict(inputs={str(p):t.digest(p) for p in paths}, prior=rr.plan(), seeds=SEEDS,
                banks=tasks(), stages=2, epochs=20, replay_order=[["replay"],["replay","dev"]])


def examples(answers, cycle):
    check(cycle in (1,2),"invalid cycle")
    banks=tasks()
    def select(k,success):
        return [(q,f" {n}\n") for (q,n),answer in zip(banks[k],answers[k],strict=True)
                if correct(answer,n)==success]
    repairs=select("dev" if cycle==1 else "second",False)
    replay=select("replay",True)
    if cycle==2:
        replay+=select("dev",True)
    check(not ({q for q,_ in repairs}&{q for q,_ in replay}),"repair/replay overlap")
    return repairs,replay


def initial(out,seed):
    if seed==42:
        path=out/"cycle-1.slie"
        shutil.copyfile(REFERENCE/path.name,path)
        return path,json.loads((REFERENCE/"parent.json").read_text())["fit"]
    first,second=t.lessons()
    text="".join(s.encode().hex()+"\n" for q,n in first for s in (q,q+f" {n}.\n"))
    rows=subprocess.check_output([BUILD/"slie","tokenize-batch",MODEL],text=True,input=text,timeout=60)
    ids=[line.split() for line in rows.splitlines()]
    check(len(ids)==2*len(first),"initial examples")
    payload=""
    for q,full in zip(ids[::2],ids[1::2],strict=True):
        check(q and full[:len(q)]==q and len(full)>len(q),"initial boundary")
        payload+=str(len(q))+" "+" ".join(full)+"\n"
    path=out/"cycle-0.slie"
    raw=subprocess.check_output([BUILD/"slie-fit",MODEL,path,"--seed",str(seed),"--epochs","20"],
                                input=payload,text=True,timeout=180)
    root=dict(line.split("\t",1) for line in raw.splitlines())
    (out/"root.json").write_text(json.dumps(root))
    return c.fit(BUILD,MODEL,out,1,None,path,root["adapter_id"],examples=second)


def evaluate(engine,path,report):
    v=engine._stage(path,report["adapter_id"],report["parent_id"])
    try:
        data=rr.measure(engine,v)
        for name,rows in tasks().items():
            if name not in data:
                data[name]=[a for i in range(0,len(rows),24)
                            for a in c.measure(engine,v,[q for q,n in rows[i:i+24]])]
        check(engine.stats()["resident"]==0, "remaining cache")
        return data
    finally:
        check(engine._retire(v),"retire failed")


def run(root,seed):
    check(seed in SEEDS,"seed")
    out=root/str(seed)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(plan()))
    path,report=initial(out,seed)
    with c.Engine(MODEL,backend="metal",slots=2048,concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"),"wrong library")
        for stage in range(3):
            answers=evaluate(engine,path,report)
            if seed==42 and stage<2:
                old=json.loads((REFERENCE/("parent.json","redirect.json")[stage]).read_text())
                check(all(answers[k]==v for k,v in old["answers"].items()),"reference drift")
            record=dict(stage=stage,seed=seed,fit=report,answers=answers,digest=t.digest(path))
            (out/f"{stage}.json").write_text(json.dumps(record,allow_nan=False))
            print(seed,stage,report["adapter_id"],flush=True)
            if stage==2:
                break
            repairs,replay=examples(answers,stage+1)
            print("repairs / replay",len(repairs),len(replay),flush=True)
            target=out/f"update-{stage+1}"
            target.mkdir()
            if not repairs or not replay:
                (out/"stop.json").write_text(json.dumps(dict(stage=stage,reason="empty split")))
                break
            parent=report["adapter_id"]
            if seed==42 and stage==0:
                path=target/"redirect.slie"
                shutil.copyfile(REFERENCE/path.name,path)
                report=json.loads((REFERENCE/"redirect.json").read_text())["fit"]
            else:
                path,report=rr.fit(target,path,"redirect",repairs,replay)
            if not path:
                (out/"stop.json").write_text(json.dumps(dict(stage=stage,reason="no improvement")))
                break
            check(report["parent_id"]==parent,"parent mismatch")


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]))
