"""Bind training seeds to adapter headers and replay changed answers through retirement."""
from pathlib import Path
import hashlib
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_replication import (ARMS,SEED_SET,ALL,read,check,prepare,main,
                                           q,digest,validate,audit_answers)


def bind(raw,seed,body,checkpoint,info):
    prefix=(f"final-down-v1/log2/seed{seed}\nno-loss-stop-v1\n"
            "shared-prefix-v1\nbatch-suffixes-v1\n").encode()
    recipe=hashlib.sha256(prefix+body).digest()
    check(len(raw)>152 and raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==checkpoint,
          "wrong checkpoint or adapter type")
    check(raw[56:88]==recipe and recipe.hex()==info["recipe_id"] and raw[88:120]==bytes(32),
          "wrong seed, examples, flags or parent")
    check(hashlib.sha256(raw[:-32]).digest()==raw[-32:] and raw[-32:].hex()==info["adapter_id"],
          "wrong adapter digest")


def interleave(engine,path,adapter,prompts):
    """Retire on the first candidate token. All previously submitted requests must drain."""
    pending={}
    timing={}
    banks=[{},{}]
    def submit(index,version,p):
        key=engine._submit(version,p,16)
        pending[key]=(index,p)
        banks[index][p]=dict(raw="",generated=[])
    def step():
        observed=False
        for event in engine.tick():
            index,p=pending[event.id]
            if index==0 and p==prompts[0] and "stage_ms" in timing:
                timing.setdefault("next_base_ms",1000*(time.monotonic()-start))
            row=banks[index][p]
            row["raw"]+=event.piece.hex()
            row["generated"].append(event.token)
            if event.finish or b"\n" in event.piece:
                if not event.finish:
                    check(engine.cancel(event.id),"cancel failed")
                del pending[event.id]
            elif index==1:
                observed=True
        return observed
    submit(0,0,prompts[0])
    for _ in range(256):
        step()
        if banks[0][prompts[0]]["generated"]:
            break
    check(pending and banks[0][prompts[0]]["generated"],"no base stream during stage")
    start=time.monotonic()
    slot=engine._stage(path,adapter,q.BASE,final_down=True)
    timing["stage_ms"]=1000*(time.monotonic()-start)
    retired=False
    try:
        submit(1,slot,prompts[0])
        for p in prompts[1:]:
            submit(0,0,p)
            submit(1,slot,p)
        for _ in range(256):
            if step() and not retired:
                check(engine._retire(slot),"retirement rejected")
                retired=True
                try:
                    engine._submit(slot,prompts[0],16)
                except ValueError as exc:
                    check("inactive model version" in str(exc),"unexpected submit failure")
                else:
                    raise ValueError("retired version accepted new work")
            if not pending:
                break
        check(retired and not pending,"no live retirement or incomplete streams")
        check(not any(engine.stats()[k] for k in ("active","queued","reserved")),"undrained state")
        check("next_base_ms" in timing,"base stream did not resume")
        return banks,timing
    finally:
        if not retired:
            engine._retire(slot)


def run(build,model,library,source,feedback,scaffold,out,record):
    main("audit",build,model,library,source,feedback,scaffold,out)
    inputs,_=prepare(build,model,library,source,feedback,scaffold)
    checkpoint=digest(model)
    base=read(out,"base")[0]
    records=[]
    results={}
    with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as engine:
        check(Path(engine._lib._name).samefile(library),"library mismatch")
        for arm in ARMS:
            for seed in SEED_SET:
                key=f"{arm}-{seed}"
                path=out/(key+".slie")
                info=read(out,key+"-fit")["info"]
                bind(path.read_bytes(),seed,inputs[arm][0],checkpoint,info)
                trial=read(out,key)[0]
                changed=[t for t in ALL if base[q.prompt(t)]["generated"]!=trial[q.prompt(t)]["generated"]]
                check(changed,"no changed answers for retirement")
                results[key]=[]
                # A one-token stream ends before staging. Pair it with a longer stream.
                changed.sort(key=lambda t:len(base[q.prompt(t)]["generated"]))
                count=len(changed)
                while changed:
                    tasks=[changed.pop()]
                    if changed:
                        tasks.append(changed.pop(0))
                    prompts=list(map(q.prompt,tasks))
                    banks,timing=interleave(engine,path,info["adapter_id"],prompts)
                    for expected,actual in zip((base,trial),banks,strict=True):
                        validate([{p:expected[p] for p in prompts},actual],tasks)
                    records.extend(banks)
                    results[key].append(dict(banks=banks,timing=timing))
                print(key,count,"changed prompts",len(results[key]),"retirements",flush=True)
    count=audit_answers(build/"slie",model,records)
    with record.open("x") as f:
        json.dump(dict(driver=digest(__file__),plan=digest(out/"plan.json"),traces=results),f)
    print("in-flight records",count)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
