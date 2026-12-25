"""Obtain independent model repairs from synthetic counterexamples and verbal hints."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_trial import (panel,q,verdict,oracle,replay,Sampler,digest,validate,
                                     check,audit_answers)
from experiments.slice_retries import read
from experiments.audit_slice import audit,status

CLUES={
    "drop_tail":"Stop at the length of items minus k. A negative zero endpoint would be wrong.",
    "tail":"Start at the length of items minus k. A negative zero start would be wrong.",
    "reverse_head":"Slice out the first k items, reverse that slice, then concatenate the suffix.",
    "reverse_tail":"Split at the length minus k, and concatenate the prefix with the reversed suffix.",
    "back":"First get the prefix of length k. Then reverse that slice with step -1."}
TASKS=[t for t in panel("fit") if t[0] in CLUES]
SEEDS=(None,11,83,137)


def render(t,base):
    n,k,expected,got=verdict(t,base[q.prompt(t)]).witness
    example=f"For items={list(range(n))}, k={k}, expected {list(expected)}."
    demo=f"For items={list(range(6))}, k=3, expected {list(oracle(t[0],6,3))}."
    return q.prompt((*t[:-1]," ".join((t[-1],example,demo,CLUES[t[0]]))))


def plan(source,base):
    return dict(driver=digest(__file__),source=digest(source/"base.json"),seeds=SEEDS,
                prompts=[render(t,base) for t in TASKS],release=False)


def repairs(build,model,source,out):
    base=read(source,"base")[0]
    check(read(out,"plan")==json.loads(json.dumps(plan(source,base))),"feedback plan changed")
    records=[]
    accepted={}
    for i in range(len(SEEDS)):
        pair=read(out,str(i))
        validate(pair,TASKS)
        records.extend(pair)
        for t in TASKS:
            p=q.prompt(t)
            if p not in accepted and verdict(t,pair[0][p]).status=="pass":
                check(status(t,base)=="wrong" and status(t,pair[0])=="pass","feedback audit")
                accepted[p]=bytes.fromhex(pair[0][p]["raw"]).partition(b"\n")[0].decode()+"\n"
                print(t[0],SEEDS[i],accepted[p].strip())
    print("feedback traces",audit_answers(build/"slie",model,records))
    return accepted


def main(build,model,library,source,out):
    audit(build,model,library,source)
    out.mkdir(mode=0o700,exist_ok=False)
    base=read(source,"base")[0]
    (out/"plan.json").write_text(json.dumps(plan(source,base)))
    with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as engine:
        check(Path(engine._lib._name).samefile(library),"library mismatch")
        for i,seed in enumerate(SEEDS):
            worker=engine if seed is None else Sampler(engine,seed)
            pair=replay(worker,0,TASKS,lambda t:render(t,base))
            (out/f"{i}.json").write_text(json.dumps(pair))
    repairs(build,model,source,out)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
