"""Distill verified interval corrections without a serving change."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import interval_recheck as c
from experiments.interval_strategy import q,r,check,save,TASKS,BOUNDS
from experiments.slice_repair_fit import SEEDS,bind

FRESH=[]
for i,(name,x,y,unit,price) in enumerate((
        ("milestones","p","q","mile marker",1),("floors","bottom","top","floor",1),
        ("rows","u","v","row",1),("chapters","alpha","omega","chapter",1),
        ("buses","small","large","bus",2),("lockers","m","n","locker",7),
        ("stations","west","east","station",8),("crates","origin","target","crate",9))):
    for j,(left,right) in enumerate(BOUNDS):
        condition=(("including both limits", "excluding the last only", "excluding the first only",
                    "excluding both limits")[j] if i%2 else
                   f"{'including' if left else 'excluding'} {x} and {'including' if right else 'excluding'} {y}")
        action="How many are selected?" if price==1 else f"What is the bill at {price} dollars per selected {unit}?"
        desc=f"Select every {unit} numbered from {x} to {y}, {condition}. Assume {x} < {y}. {action}"
        FRESH.append(((left,right,price),name,x,y,desc))


def prepare(build,model,source):
    base,worked=[r.read(source,a)[0] for a in ("direct","examples")]
    train,guards={},{}
    for t in TASKS:
        p=q.prompt(t)
        state=c.classify(t,base[p])
        if state=="pass":
            guards[p]=base[p]["generated"]
        if state=="fail" and c.classify(t,worked[p])=="pass":
            train[p]=bytes.fromhex(worked[p]["raw"]).partition(b"\n")[0].decode()+"\n"
            check(c.classify(t,dict(raw=train[p].encode().hex()))=="pass","bad target")
    body,counts=r.payload(build/"slie",model,train,guards,body_only=True)
    return train,guards,body,counts


def compare(train,base,trial):
    panels=dict(fit=[t for t in TASKS if q.prompt(t) in train],original=TASKS,
                count=FRESH[:16],cost=FRESH[16:])
    result={}
    for name,tasks in panels.items():
        a,ga,_=c.assess(tasks,base)
        b,gb,_=c.assess(tasks,trial)
        result[name]=[len(a),len(b),len(b-a),len(a-b),sorted(gb-ga),sorted(ga-gb)]
    return result


def gate(rows):
    return len(rows)==len(SEEDS) and all(row["fit"][2] and row["count"][4] and row["cost"][4]
        and not any(v[3] for v in row.values()) for row in rows)


def run(mode,build,model,lib,source,out):
    check(mode in ("run","audit"),"mode")
    c.run(build,model,lib,source)
    train,guards,body,counts=prepare(build,model,source)
    tasks=TASKS+FRESH
    check(len(set(map(q.prompt,tasks)))==64,"overlap")
    for t in tasks:
        c.s.sites(t)
    plan=dict(driver=r.digest(__file__),checker=r.digest(c.interval_checks.__file__),review=r.digest(c.__file__),
              model=r.digest(model),source=r.digest(source/"plan.json"),trainer=r.digest(build/"slie-fit-down"),
              training=train,guards=guards,counts=counts,body=hashlib.sha256(body).hexdigest(),
              seeds=SEEDS,tasks=tasks,release=False,criterion="both seeds gain fit, complete count and cost groups, no losses")
    def verify(path,seed,info):
        r.verify(path,info,counts)
        bind(path.read_bytes(),seed,body,plan["model"],info)
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save(out,"plan",plan)
        print(len(train),len(guards),counts,flush=True)
        with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as e:
            check(Path(e._lib._name).samefile(lib),"wrong library")
            base=r.replay(e,0,tasks)
            save(out,"base",base)
            for seed in SEEDS:
                path=out/f"{seed}.slie"
                start=time.monotonic()
                data=subprocess.check_output([build/"slie-fit-down",model,path,"--seed",str(seed),*r.FLAGS],
                                             input=body,timeout=600)
                info=dict(line.split("\t") for line in data.decode().splitlines())
                verify(path,seed,info)
                save(out,f"{seed}-fit",dict(info=info,seconds=time.monotonic()-start))
                slot=e._stage(path,info["adapter_id"],q.BASE,final_down=True)
                try:
                    pair=r.replay(e,slot,tasks)
                    save(out,str(seed),pair)
                finally:
                    check(e._retire(slot),"failed retirement")
                save(out,f"{seed}-retired",q.trace(e,0,tasks,4))
                print(seed,compare(train,base[0],pair[0]),flush=True)
    check(r.read(out,"plan")==json.loads(json.dumps(plan)),"plan changed")
    banks=r.read(out,"base")
    r.validate(banks,tasks)
    original={q.prompt(t):banks[0][q.prompt(t)] for t in TASKS}
    r.validate([original,r.read(source,"direct")[0]],TASKS)
    rows=[]
    for seed in SEEDS:
        verify(out/f"{seed}.slie",seed,r.read(out,f"{seed}-fit")["info"])
        pair=r.read(out,str(seed))
        r.validate(pair,tasks)
        retired=r.read(out,f"{seed}-retired")
        r.validate([banks[0],retired],tasks)
        banks.extend([*pair,retired])
        rows.append(compare(train,banks[0],pair[0]))
    print("verified",r.audit_answers(build/"slie",model,banks),rows,"gate",gate(rows))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
