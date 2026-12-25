"""Compare isolated correction sets and their union across two initializations."""
from pathlib import Path
import sys
import json
import hashlib
import subprocess
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_scaffold import collect,repairs,audit,check,q,read,digest,status,validate,audit_answers,replay
from experiments.slice_trial import (panel,examples,SEEDS,payload,verify,ARITHMETIC,BITS,slice_checks)
from experiments.slice_transfer import TASKS,score,expected

SEED_SET=(17,101)
ARMS=("single","assisted","combined")
HELD=(
    ("window","Take up to three entries starting at index cut.",
     lambda a,k:a[k:k+3],lambda n,k:range(k,min(k+3,n))),
    ("exclude","Remove up to two elements starting at index cut.",
     lambda a,k:a[:k]+a[k+2:],lambda n,k:[i for i in range(n) if not k<=i<k+2]),
    ("double","Return the block from index cut up to but excluding twice cut.",
     lambda a,k:a[k:k+k],lambda n,k:range(k,min(2*k,n))),
    ("middle","Take every second entry from index cut through the next four positions inclusive.",
     lambda a,k:a[k:k+5:2],lambda n,k:range(k,min(k+5,n),2)),
    ("front","Prepend a copy of the first cut elements to the whole list.",
     lambda a,k:a[:k]+a,lambda n,k:list(range(k))+list(range(n))),
    ("end","Append a copy of the last cut elements to the whole list.",
     lambda a,k:a+a[len(a)-k:],lambda n,k:list(range(n))+list(range(n-k,n))),
    ("bookends","Return the first cut elements followed by the last cut elements, allowing overlap.",
     lambda a,k:a[:k]+a[len(a)-k:],lambda n,k:list(range(k))+list(range(n-k,n))),
    ("inverted","Return the last cut elements followed by the first cut elements, allowing overlap.",
     lambda a,k:a[len(a)-k:]+a[:k],lambda n,k:list(range(n-k,n))+list(range(k))),
    ("thirds","Of the last cut entries, take every third starting with the first of that block.",
     lambda a,k:a[len(a)-k::3],lambda n,k:range(n-k,n,3)),
    ("before","Exclude the last cut entries and return even-indexed entries of what is left.",
     lambda a,k:a[:len(a)-k:2],lambda n,k:range(0,n-k,2)),
    ("odd","Exclude the last cut entries and return odd-indexed entries of what is left.",
     lambda a,k:a[1:len(a)-k:2],lambda n,k:range(1,n-k,2)),
    ("backwards","Omit the last cut elements and read the remaining elements in reverse order.",
     lambda a,k:a[:len(a)-k][::-1],lambda n,k:range(n-k-1,-1,-1)))
NEW=[(op,"select","rows","cut",desc+" Use list slicing on rows. 0 <= cut <= len(rows).")
     for op,desc,*_ in HELD]
RULES={op:b for op,_,a,b in HELD}
GROUPS={"fit":panel("fit"),"renamed":panel("primary"),"reworded":panel("confirmation"),
        "composed":TASKS,"reserved":NEW,"arith":list(ARITHMETIC),"bits":list(BITS)}
ALL=sum(GROUPS.values(),[])
FLAGS=["--share-prefix","--batch-suffixes","--no-loss-stop"]


def check_rules():
    for n in range(65):
        for k in range(n+1):
            for _,_,a,b in HELD:
                check(tuple(a(list(range(n)),k))==tuple(b(n,k)),"reserved specification mismatch")
            for t in TASKS:
                check(expected(t,n,k)==expected(t,n,k,True),"composition mismatch")


def passed(t,bank):
    if t in NEW:
        return slice_checks.verify("rows","cut",bytes.fromhex(bank[q.prompt(t)]["raw"]),
            lambda n,k:tuple(RULES[t[0]](n,k)),limit=64).status=="pass"
    if t in TASKS:
        return score(t,bank,True)=="pass"
    return status(t,bank)=="pass"


def report(base,test):
    result={}
    for name,group in GROUPS.items():
        def hits(bank):
            return {t[1] if name in ("arith","bits") else t[0] for t in group if passed(t,bank)}
        a,b=hits(base),hits(test)
        result[name]=dict(before=len(a),after=len(b),gain=sorted(b-a),loss=sorted(a-b))
    return result


def gate(rows):
    return len(rows)==len(SEED_SET) and all(
        row["reserved"]["gain"] and row["reworded"]["gain"] and
        not any(part["loss"] for part in row.values()) for row in rows)


def prepare(build,model,library,source,feedback,scaffold):
    audit(build,model,library,source)
    check_rules()
    single,guards=examples(read(source,"base")[0],
                           [read(source,f"sample-{i}")[0] for i in range(len(SEEDS))])
    assisted=repairs(build,model,source,feedback)
    extra=collect(build,model,source,scaffold)
    assisted={**extra,**assisted}
    check(single and assisted and single.keys().isdisjoint(assisted),"invalid repair sets")
    sets=dict(single=single,assisted=assisted,combined=single|assisted)
    inputs={key:payload(build/"slie",model,value,guards) for key,value in sets.items()}
    spec=dict(driver=digest(__file__),source=digest(source/"plan.json"),seeds=SEED_SET,
              arms=ARMS,flags=FLAGS,groups=GROUPS,train=sets,guards=guards,release=False,
              criterion="both seeds gain on reserved and reworded panels with no loss anywhere",
              payloads={key:hashlib.sha256(body).hexdigest() for key,(body,_) in inputs.items()})
    return inputs,json.loads(json.dumps(spec))


def main(mode,build,model,library,source,feedback,scaffold,out):
    inputs,plan=prepare(build,model,library,source,feedback,scaffold)
    def save(key,value):
        (out/(key+".json")).write_text(json.dumps(value,allow_nan=False))
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save("plan",plan)
        with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as engine:
            check(Path(engine._lib._name).samefile(library),"library mismatch")
            base=replay(engine,0,ALL)
            save("base",base)
            for arm in ARMS:
                body,counts=inputs[arm]
                for seed in SEED_SET:
                    key=f"{arm}-{seed}"
                    path=out/(key+".slie")
                    start=time.monotonic()
                    output=subprocess.check_output([build/"slie-fit-down",model,path,"--seed",str(seed),
                                                    *FLAGS],input=body,timeout=600)
                    info=dict(x.split("\t") for x in output.decode().splitlines())
                    verify(path,info,counts)
                    save(key+"-fit",dict(info=info,seconds=time.monotonic()-start))
                    slot=engine._stage(path,info["adapter_id"],q.BASE,final_down=True)
                    try:
                        trial=replay(engine,slot,ALL)
                        save(key,trial)
                    finally:
                        check(engine._retire(slot),"retire failed")
                    restored=q.trace(engine,0,ALL,4)
                    validate([base[0],restored],ALL)
                    save(key+"-retired",restored)
                    print(key,report(base[0],trial[0]),flush=True)
    elif mode!="audit":
        raise ValueError("invalid mode")
    check(read(out,"plan")==plan,"replication plan mismatch")
    banks=read(out,"base")
    validate(banks,ALL)
    base=banks[0]
    old=read(source,"base")[0]
    validate([old,{p:base[p] for p in old}],panel("fit")+panel("primary")+panel("confirmation")+
             list(ARITHMETIC)+list(BITS))
    ids=set()
    summary={}
    for arm in ARMS:
        rows=[]
        for seed in SEED_SET:
            key=f"{arm}-{seed}"
            info=read(out,key+"-fit")["info"]
            verify(out/(key+".slie"),info,inputs[arm][1])
            check(info["adapter_id"] not in ids,"repeated adapter")
            ids.add(info["adapter_id"])
            trial=read(out,key)
            validate(trial,ALL)
            restored=read(out,key+"-retired")
            validate([base,restored],ALL)
            banks.extend([*trial,restored])
            rows.append(report(base,trial[0]))
        summary[arm]=dict(rows=rows,passed=gate(rows))
        print(arm,"gate",gate(rows))
    print("replication records",audit_answers(build/"slie",model,banks))
    if mode=="run":
        save("summary",summary)
    else:
        check(summary==read(out,"summary"),"summary mismatch")


if __name__=="__main__":
    main(sys.argv[1],*map(Path,sys.argv[2:]))
