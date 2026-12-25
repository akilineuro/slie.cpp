"""Offline comparison of two retry generators with an identical acceptance rule."""
from pathlib import Path
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_trial import (panel,ARITHMETIC,BITS,check,validate,audit_answers,
    q,verdict,hint,replay,Sampler,digest)
from experiments.audit_slice import audit,status

FRESH=(
    ("drop_tail","Remove a suffix of length offset from logs."),
    ("tail","Extract the suffix of logs of length offset."),
    ("left","Rotate logs to the left by offset places."),
    ("right","Rotate logs to the right by offset places."),
    ("reverse_head","Reverse the prefix of logs of length offset, retaining the untouched suffix."),
    ("reverse_tail","Preserve all but the final offset elements of logs and append those elements backwards."),
    ("skip","Take logs at indices offset, offset + 2, offset + 4 and so on until the end."),
    ("back","Extract a prefix of length offset from logs and return it backwards."),
    ("stride","Extract the elements at even indices in the prefix of logs of length offset."),
    ("flip","Remove a prefix of length offset from logs, then reverse the remaining list."))
GROUPS={"primary":panel("primary"),"confirmation":panel("confirmation"),
        "fresh":[(op,"process","logs","offset",desc+" Use slices. 0 <= offset <= len(logs).")
                 for op,desc in FRESH]}
LISTS=sum(GROUPS.values(),[])
CONTROLS=list(ARITHMETIC)+list(BITS)
ALL=LISTS+CONTROLS
SEEDS=(None,43)
ARMS=("frozen","adapter")


def select(t,direct,retries):
    """Return only the accepted first line or preserve the original response."""
    if verdict(t,direct).status=="wrong":
        for row in retries:
            if verdict(t,row).status=="pass":
                return bytes.fromhex(row["raw"]).partition(b"\n")[0]+b"\n"
    return bytes.fromhex(direct["raw"])


def read(root,key):
    return json.loads((root/(key+".json")).read_text())


def plan(source):
    return dict(driver=digest(__file__),audit=digest(sys.modules[audit.__module__].__file__),
                source=digest(source/"plan.json"),adapter=digest(source/"candidate.slie"),
                tasks=ALL,hints=[hint(t) for t in LISTS],seeds=SEEDS,arms=ARMS,
                gate="adapter must beat frozen retries on fresh tasks with no losses",release=False)


def eligible(base):
    return [t for t in LISTS if verdict(t,base[q.prompt(t)]).status=="wrong"]


def assess(build,model,library,source,out):
    audit(build,model,library,source)
    check(read(out,"plan")==json.loads(json.dumps(plan(source))),"plan mismatch")
    records=read(out,"direct")
    validate(records,ALL)
    base=records[0]
    old=read(source,"base")[0]
    shared=GROUPS["primary"]+GROUPS["confirmation"]+CONTROLS
    validate([{q.prompt(t):bank[q.prompt(t)] for t in shared} for bank in (base,old)],shared)
    wrong=eligible(base)
    results={}
    for arm in ARMS:
        attempts=[]
        for i in range(len(SEEDS)):
            pair=read(out,f"{arm}-{i}")
            validate(pair,wrong)
            records.extend(pair)
            attempts.append(pair[0])
        delivered=base.copy()
        for t in wrong:
            p=q.prompt(t)
            answer=select(t,base[p],(a[p] for a in attempts))
            if answer!=bytes.fromhex(base[p]["raw"]):
                delivered[p]=dict(raw=answer.hex())
                check(status(t,base)=="wrong" and status(t,delivered)=="pass","unsafe switch")
        results[arm]=delivered
    restored=read(out,"retired")
    validate([base,restored],ALL)
    print("retry traces",audit_answers(build/"slie",model,[*records,restored]))
    passed=True
    for name,group in GROUPS.items():
        success=[{t[0] for t in group if status(t,bank)=="pass"} for bank in (base,*results.values())]
        direct,frozen,adapter=success
        print(name,"eligible",sum(t in wrong for t in group),"scores",*map(len,success),
              "frozen gains",sorted(frozen-direct),"adapter gains",sorted(adapter-direct))
        passed &= frozen<=adapter and (name!="fresh" or frozen<adapter)
    print("adapter retry gate",passed)
    return passed


def run(build,model,library,source,out):
    audit(build,model,library,source)
    out.mkdir(mode=0o700,exist_ok=False)
    def save(name,value):
        (out/(name+".json")).write_text(json.dumps(value,allow_nan=False))
    with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as engine:
        check(Path(engine._lib._name).samefile(library),"library mismatch")
        save("plan",plan(source))
        direct=replay(engine,0,ALL)
        save("direct",direct)
        wrong=eligible(direct[0])
        print("retry tasks",len(wrong),flush=True)
        slot=engine._stage(source/"candidate.slie",read(source,"fit")["info"]["adapter_id"],
                           q.BASE,final_down=True)
        try:
            for arm,index in zip(ARMS,(0,slot)):
                for i,seed in enumerate(SEEDS):
                    worker=engine if seed is None else Sampler(engine,seed)
                    save(f"{arm}-{i}",replay(worker,index,wrong,hint))
        finally:
            check(engine._retire(slot),"retirement failed")
        save("retired",q.trace(engine,0,ALL,4))
    assess(build,model,library,source,out)


if __name__=="__main__":
    {"run":run,"audit":assess}[sys.argv[1]](*map(Path,sys.argv[2:]))
