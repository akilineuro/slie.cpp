"""Local first-line delivery with at most two retries, checked against the offline matrix."""
import json
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_retry_matrix import audit,winners
from experiments.slice_retry_matrix import (r,q,check,hint,classify,LISTS,ALL,CONTROLS)
from slie_cpp import retries

POLICIES={"frozen":(("frozen",0),("frozen",1))}
for seed in r.SEED_SET:
    key=f"single-{seed}"
    POLICIES[f"mixed-{seed}"]=(("frozen",0),(key,0))


def verify(index,line):
    t=ALL[index]
    if t in CONTROLS:
        return "unknown"
    row=dict(raw=line.hex())
    answer=classify(t,row)
    if answer=="wrong":
        return "fail"
    if answer=="pass" and classify(t,row,True)=="pass":
        return "pass"
    return "unknown"


def choices(policy,index,slots):
    t=ALL[index]
    check(t in LISTS,"unrelated retry")
    return retries.RetryPlan(tuple(retries.Retry(slots[key],hint(t),.75 if i else 0,43)
                                   for key,i in POLICIES[policy]))


def flatten(result):
    return dict(index=result.index,accepted=result.accepted,line=result.line.hex(),
                attempts=[dict(raw=a.raw.hex(),generated=list(a.tokens)) for a in result.attempts])


def verify_results(data,base,pairs):
    selected=winners(base,pairs)
    tasks=set(pairs[0][0])
    rows=data["rows"]
    check(len(rows)==len(ALL) and {v["index"] for v in rows}==set(range(len(ALL))),"missing result")
    total=0
    for row in rows:
        p=q.prompt(ALL[row["index"]])
        count=selected.get(p,len(pairs) if p in tasks else 0)
        expected=[base[p]]+[pair[0][p] for pair in pairs[:count]]
        check(row["accepted"] is (p in selected) and len(row["attempts"])==len(expected),
              "wrong decision or wasted retry")
        for attempt,ref in zip(row["attempts"],expected,strict=True):
            check(all(attempt[k]==ref[k] for k in ("raw","generated")),"changed delivery trace")
        chosen=expected[-1] if p in selected else expected[0]
        line,sep,_=bytes.fromhex(chosen["raw"]).partition(b"\n")
        check(row["line"]==(line+sep).hex(),"unverified output")
        total+=count
    check(data["seconds"]>0,"invalid duration")
    return total,[(t[0],selected[q.prompt(t)]) for t in LISTS if q.prompt(t) in selected]


def run(mode,build,model,library,root,matrix,out):
    check(mode in ("run","audit"),"invalid mode")
    base,_=audit(build,model,library,root,matrix)
    spec=dict(driver=r.digest(__file__),helper=r.digest(retries.__file__),
              audit=r.digest(sys.modules[audit.__module__].__file__),matrix=r.digest(matrix/"plan.json"),
              policies=POLICIES,width=4,release=False)
    def save(name,value):
        with (out/(name+".json")).open("x") as f:
            json.dump(value,f,allow_nan=False)
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save("plan",spec)
    check(r.read(out,"plan")==json.loads(json.dumps(spec)),"changed delivery plan")
    for name,policy in POLICIES.items():
        pairs=[r.read(matrix,key)["pairs"][i] for key,i in policy]
        if mode=="run":
            with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as e:
                check(Path(e._lib._name).samefile(library),"library mismatch")
                slots={"frozen":0}
                try:
                    for key,_ in policy:
                        if key not in slots:
                            slots[key]=e._stage(root/(key+".slie"),r.read(matrix,"plan")["adapters"][key],
                                                q.BASE,final_down=True)
                    start=monotonic()
                    rows=[flatten(row) for row in retries.first_lines(e,map(q.prompt,ALL),
                          width=4,verify=verify,alternative=lambda i:choices(name,i,slots))]
                    duration=monotonic()-start
                    check(not any(e.stats()[k] for k in ("queued","active","reserved")),"not drained")
                    save(name,dict(rows=rows,seconds=duration))
                finally:
                    for slot in slots.values():
                        if slot:
                            check(e._retire(slot),"retire failed")
        data=r.read(out,name)
        print(name,verify_results(data,base,pairs),round(data["seconds"],3),flush=True)


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
