"""Finish a host-provided partial expression. Score the complete line."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_feedback import (read,render,plan,repairs,audit,TASKS,SEEDS,q,check,
                                        status,replay,Sampler,validate,audit_answers,digest)
from experiments.slice_trial import verdict

START={"drop_tail":" items[:len(items)", "tail":" items[len(items)",
       "back":" items[:k]", "reverse_head":" items[:k]", "reverse_tail":" items[:len(items)"}


def spec(source,base):
    return dict(driver=digest(__file__),feedback=plan(source,base),prefixes=START)


def collect(build,model,source,out):
    base=read(source,"base")[0]
    check(read(out,"plan")==json.loads(json.dumps(spec(source,base))),"scaffold changed")
    records=[]
    accepted={}
    for i in range(len(SEEDS)):
        pair=read(out,str(i))
        validate(pair,TASKS)
        records.extend(pair)
        for t in TASKS:
            p=q.prompt(t)
            suffix=bytes.fromhex(pair[0][p]["raw"])
            if not suffix.partition(b"\n")[0].strip():
                continue
            raw=START[t[0]].encode()+suffix
            row=dict(raw=raw.hex())
            if p not in accepted and verdict(t,row).status=="pass":
                check(status(t,base)=="wrong" and status(t,{p:row})=="pass","scaffold audit")
                accepted[p]=raw.partition(b"\n")[0].decode()+"\n"
                print(t[0],SEEDS[i],accepted[p].strip())
    print("assisted traces",audit_answers(build/"slie",model,records))
    return accepted


def main(build,model,library,source,out):
    audit(build,model,library,source)
    out.mkdir(mode=0o700,exist_ok=False)
    base=read(source,"base")[0]
    (out/"plan.json").write_text(json.dumps(spec(source,base)))
    with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as engine:
        check(Path(engine._lib._name).samefile(library),"library mismatch")
        for i,seed in enumerate(SEEDS):
            worker=engine if seed is None else Sampler(engine,seed)
            pair=replay(worker,0,TASKS,lambda t:render(t,base)+START[t[0]])
            (out/f"{i}.json").write_text(json.dumps(pair))
    collect(build,model,source,out)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
