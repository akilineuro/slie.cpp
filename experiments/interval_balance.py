"""Equal target budgets, different correction coverage. Offline only."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import interval_fit as f, interval_reserve as h
from experiments.interval_fit import SEEDS, q,r,c,check,save,bind,BOUNDS
from experiments.formula_fit import encode
from experiments.token_traces import vocabulary
from experiments.slice_repair_replay import wins

POOL=f.TASKS+f.FRESH
SELECT=(("pages",2),("pages",3),("days",1),("lockers",0),("lockers",1),
        ("lockers",2),("lockers",3),("stations",0))


def target(t):
    (left,right,price),name,x,y,_=t
    count=f"{y} - {x}"+{0:" - 1",1:"",2:" + 1"}[left+right]
    if price!=1:
        count=f"({count}) * {price}" if name=="stations" else f"({count}) *{price}"
    return " "+count+"\n"


def prepare(base):
    index={(t[1],BOUNDS.index(t[0][:2])):t for t in POOL}
    tasks=[index[key] for key in SELECT]
    check(len(set(tasks))==8 and Counter(t[0][:2] for t in tasks)==Counter({b:2 for b in BOUNDS}),
          "unbalanced")
    train={}
    for t in tasks:
        p=q.prompt(t)
        check(c.classify(t,base[p])=="fail","not a confirmed failure")
        train[p]=target(t)
        check(c.classify(t,dict(raw=train[p].encode().hex()))=="pass","reference failed")
    return train


def panel(tasks,bank):
    return {t[1]+"/"+str(BOUNDS.index(t[0][:2])) for t in tasks if h.passed(t,bank)}


def complete(tasks,passed):
    return {t[1] for t in tasks if all(t[1]+"/"+str(i) in passed for i in range(4))}


def measure(bank,training):
    result={"controls":wins(bank)}
    for name,tasks in (("down",h.HELD[:16]),("fee",h.HELD[16:])):
        result[name]=panel(tasks,bank)
        result[name+"_groups"]=complete(tasks,result[name])
    for name,prompts in training.items():
        result[name]={key for key in prompts if c.classify(next(t for t in POOL if q.prompt(t)==key),bank[key])=="pass"}
    result["pool"]=c.assess(POOL,bank)[0]
    return result


def delta(base,row):
    return {k:[len(a),len(row[k]),len(row[k]-a),len(a-row[k])] for k,a in base.items()}


def eligible(base,old,new):
    return (len(old)==len(new)==len(SEEDS) and all(
        row["balanced"]-base["balanced"] and all(a<=row[k] for k,a in base.items())
        and all(row[k]-(base[k]|prior[k]) for k in ("down_groups","fee_groups"))
        for row,prior in zip(new,old,strict=True)))


def run(mode,build,model,lib,source,fit,out):
    check(mode in ("run","audit"),"mode")
    f.run("audit",build,model,lib,source,fit)
    previous=r.read(fit,"plan")
    original=r.read(fit,"base")[0]
    train=prepare(original)
    guards=previous["guards"]
    check(not train.keys()&guards.keys(),"guard overlap")
    body,counts=r.payload(build/"slie",model,train,guards,body_only=True)
    check(counts==previous["counts"] and len(train)==len(previous["training"]),"budget mismatch")
    ids=encode(build/"slie",model,[p+a for p,a in train.items()])
    check(set(vocabulary(build/"slie",model,{v[-1] for v in ids.values()}).values())=={(False,b"\n")},"target cut")
    tasks=POOL+h.HELD+h.CONTROL
    check(len(set(map(q.prompt,tasks)))==len(tasks)==110,"panel collision")
    for t in h.HELD:
        h.grid(t)
    plan=dict(driver=r.digest(__file__),reserve=r.digest(h.__file__),old=r.digest(fit/"plan.json"),
              tasks=tasks,train=train,counts=counts,body=hashlib.sha256(body).hexdigest(),
              seeds=SEEDS,release=False,rule="both gain fit, new complete groups in each panel beyond both controls and no losses")
    def verify(path,seed,info):
        r.verify(path,info,counts)
        bind(path.read_bytes(),seed,body,previous["model"],info)
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save(out,"plan",plan)
        for seed in SEEDS:
            path=out/f"{seed}.slie"
            start=monotonic()
            data=subprocess.check_output([build/"slie-fit-down",model,path,"--seed",str(seed),*r.FLAGS],
                                         input=body,timeout=600)
            info=dict(line.split("\t") for line in data.decode().splitlines())
            verify(path,seed,info)
            save(out,f"{seed}-fit",dict(info=info,seconds=monotonic()-start))
            print(seed,info["initial_nll"],info["training_nll"],flush=True)
        with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as e:
            check(Path(e._lib._name).samefile(lib),"wrong library")
            save(out,"base",r.replay(e,0,tasks))
            for seed in SEEDS:
                for name,folder in (("skew",fit),("balanced",out)):
                    info=r.read(folder,f"{seed}-fit")["info"]
                    slot=e._stage(folder/f"{seed}.slie",info["adapter_id"],q.BASE,final_down=True)
                    try:
                        save(out,f"{name}-{seed}",r.replay(e,slot,tasks))
                    finally:
                        check(e._retire(slot),"retirement failed")
                    print(name,seed,"replayed",flush=True)
            save(out,"retired",q.trace(e,0,tasks,4))
    check(r.read(out,"plan")==json.loads(json.dumps(plan)),"changed plan")
    banks=r.read(out,"base")
    r.validate(banks,tasks)
    def validate_pool(bank,expected):
        r.validate([{q.prompt(t):bank[q.prompt(t)] for t in POOL},expected],POOL)
    validate_pool(banks[0],original)
    training={"skew":previous["training"],"balanced":train}
    base=measure(banks[0],training)
    rows={k:[] for k in training}
    for seed in SEEDS:
        verify(out/f"{seed}.slie",seed,r.read(out,f"{seed}-fit")["info"])
        for name in rows:
            pair=r.read(out,f"{name}-{seed}")
            r.validate(pair,tasks)
            if name=="skew":
                validate_pool(pair[0],r.read(fit,str(seed))[0])
            banks.extend(pair)
            row=measure(pair[0],training)
            rows[name].append(row)
            print(name,seed,delta(base,row))
    retired=r.read(out,"retired")
    r.validate([banks[0],retired],tasks)
    print("balance records",r.audit_answers(build/"slie",model,[*banks,retired]),
          "eligible",eligible(base,rows["skew"],rows["balanced"]))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
