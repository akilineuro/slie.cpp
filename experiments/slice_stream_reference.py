"""Uncached isolated greedy references for a synthetic public prefix experiment."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_replication import ARMS,SEED_SET,read,check,q,digest,payload,panel
from experiments.audit_slice_replication import bind
from experiments.token_traces import vocabulary

PREFIX=" hello"*64
PROMPTS=[PREFIX+"\n"+q.prompt(t) for t in panel("fit")+panel("primary")[:2]]
KEYS=[f"{arm}-{seed}" for arm in ARMS for seed in SEED_SET]
LIMIT=16


def identity(build,model,library,root):
    plan=read(root,"plan")
    checkpoint=digest(model)
    ids={}
    for arm in ARMS:
        body,_=payload(build/"slie",model,plan["train"][arm],plan["guards"])
        for seed in SEED_SET:
            key=f"{arm}-{seed}"
            info=read(root,key+"-fit")["info"]
            bind((root/(key+".slie")).read_bytes(),seed,body,checkpoint,info)
            ids[key]=info["adapter_id"]
    return dict(driver=digest(__file__),model=checkpoint,library=digest(library),
                cli=digest(build/"slie"),adapters=ids,prompts=PROMPTS,limit=LIMIT)


def verify_tokens(build,model,refs):
    check(set(refs)==set(KEYS+["base"]),"missing version")
    ids={event[0] for bank in refs.values() for row in bank for event in row}
    pieces=vocabulary(build/"slie",model,ids)
    for key,bank in refs.items():
        check(len(bank)==len(PROMPTS),"missing prompt")
        if key!="base":
            check(bank!=refs["base"],"indistinguishable adapter")
        for row in bank:
            check(0<len(row)<=LIMIT,"bad length")
            for i,(token,raw,finish) in enumerate(row,1):
                stop,piece=pieces[token]
                expected="stop" if stop else "length" if i==LIMIT else None
                check(type(token) is int and raw==("" if stop else piece.hex()) and
                      finish==expected and bool(finish)==(i==len(row)),"bad token trace")


def run(build,model,library,root,out):
    spec=identity(build,model,library,root)
    refs={}
    with q.Engine(model,slots=2048,backend="metal",concurrency=1,q8=False) as engine:
        check(Path(engine._lib._name).samefile(library),"wrong library")
        for key in ["base",*KEYS]:
            slot=0 if key=="base" else engine._stage(root/(key+".slie"),spec["adapters"][key],
                                                   q.BASE,final_down=True)
            bank=[]
            try:
                for prompt in PROMPTS:
                    req=engine._submit(slot,prompt,LIMIT)
                    row=[]
                    for _ in range(256):
                        for event in engine.tick():
                            check(req==event.id and event.cached_tokens==0,"unexpected cache or id")
                            row.append([event.token,event.piece.hex(),event.finish])
                        if row and row[-1][-1]:
                            break
                    check(row and row[-1][-1],"incomplete stream")
                    bank.append(row)
            finally:
                if slot:
                    check(engine._retire(slot),"retire failure")
            refs[key]=bank
            print(key,sum(a!=b for a,b in zip(bank,refs["base"])),flush=True)
    verify_tokens(build,model,refs)
    with out.open("x") as f:
        json.dump(dict(spec=spec,refs=refs),f)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
