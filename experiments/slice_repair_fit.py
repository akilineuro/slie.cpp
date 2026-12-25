"""Train on checked single-edit repairs. Never merge or deploy a candidate."""
from pathlib import Path
from time import monotonic
import subprocess
import hashlib
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_witness import TASKS,mapping,classify,audit,q,r,check
from experiments.audit_slice_replication import bind
from experiments.formula_fit import encode
from slie_cpp import slice_repair

NEW=(
 ("final_pair","Keep the final amount entries followed by a reversed copy of them.",
  lambda a,k:a[len(a)-k:]+a[len(a)-k:][::-1],lambda n,k:list(range(n-k,n))+list(range(n-1,n-k-1,-1))),
 ("invert_end","Prepend the reversed last amount entries to the full list.",
  lambda a,k:a[len(a)-k:][::-1]+a,lambda n,k:list(range(n-1,n-k-1,-1))+list(range(n))),
 ("omit_final","Remove the last amount entries and the very first entry, allowing overlap.",
  lambda a,k:a[1:len(a)-k],lambda n,k:range(1,n-k)),
 ("skip_edge","Exclude amount entries at both ends, then keep every second item starting with the first remaining one.",
  lambda a,k:a[k:len(a)-k:2],lambda n,k:range(k,n-k,2)),
 ("skip_inner","Discard amount items from each end and take every third entry of what remains starting at the first.",
  lambda a,k:a[k:len(a)-k:3],lambda n,k:range(k,n-k,3)),
 ("two_steps","Omit the final amount entries and keep positions 0, 3, 6 and so on.",
  lambda a,k:a[:len(a)-k:3],lambda n,k:range(0,n-k,3)),
 ("final_step","Take the last amount entries and read every fourth one beginning with the first of them.",
  lambda a,k:a[len(a)-k::4],lambda n,k:range(n-k,n,4)),
 ("odds","Return every second entry starting with the second of the last amount entries.",
  lambda a,k:a[len(a)-k+1::2],lambda n,k:range(n-k+1,n,2)),
 ("echo","Return the full list followed by a copy of its first amount entries.",
  lambda a,k:a+a[:k],lambda n,k:list(range(n))+list(range(k))),
 ("three_steps","Take every third entry beginning one position after index amount.",
  lambda a,k:a[k+1::3],lambda n,k:range(k+1,n,3)),
 ("clipped","Read up to three entries starting just after index amount.",
  lambda a,k:a[k+1:k+4],lambda n,k:range(k+1,min(k+4,n))),
 ("stride_tail","Skip the first amount entries plus two more, then take every second remaining element.",
  lambda a,k:a[k+2::2],lambda n,k:range(k+2,n,2)))
UNSEEN=[(op,"adjust","values","amount",d+" Use list slicing on values. 0 <= amount <= len(values).")
        for op,d,*_ in NEW]
SEEDS=(17,101)


def derive(base,build,model):
    training={}
    guards={}
    search={}
    fixed=[]
    for t in TASKS:
        p=q.prompt(t)
        row=base[p]
        if classify(t,row,True)=="pass":
            guards[p]=row["generated"]
        hit=slice_repair.repair(t[2],t[3],bytes.fromhex(row["raw"]),lambda n,k:mapping(t,n,k))
        if hit.tried:
            search[p]=dict(tried=hit.tried,screened=hit.screened,examples=hit.examples,
                           exhausted=hit.exhausted,line=hit.line.decode() if hit.line else None)
        if hit.line:
            check(classify(t,row,True)=="wrong" and classify(t,dict(raw=hit.line.hex()),True)=="pass",
                  "independent check failed")
            fixed.append(t)
    texts=[q.prompt(t) for t in fixed]
    ids=encode(build/"slie",model,texts+[p+search[p]["line"] for p in texts])
    for p in texts:
        line=search[p]["line"]
        if sum(len(ids[s+v])-len(ids[s]) for s,v in training.items())+len(ids[p+line])-len(ids[p])>64:
            break
        training[p]=line
    check(training and not training.keys()&guards.keys(),"invalid targets")
    return training,guards,search


def rename(t):
    import re
    op,_,x,k,text=t
    desc=re.sub(r"\b("+x+"|"+k+r")\b",lambda m:"batch" if m[0]==x else "limit",text)
    return op,"transform","batch","limit",desc


def groups(training):
    fit=[t for t in TASKS if q.prompt(t) in training]
    return dict(fit=fit,other=[t for t in TASKS if t not in fit],renamed=list(map(rename,fit)),
                unseen=UNSEEN,arithmetic=list(r.ARITHMETIC),bits=list(r.BITS))


def correct(t,bank):
    p=q.prompt(t)
    if t in TASKS:
        return classify(t,bank[p],True)=="pass"
    if t in r.ARITHMETIC or t in r.BITS:
        return r.status(t,bank)=="pass"
    if t in UNSEEN:
        b=NEW[UNSEEN.index(t)][3]
        oracle=lambda n,k:tuple(b(n,k))
    else:
        original=next(s for s in TASKS if rename(s)==t)
        oracle=lambda n,k:mapping(original,n,k,True)
    return r.slice_checks.verify(t[2],t[3],bytes.fromhex(bank[p]["raw"]),oracle,limit=64).status=="pass"


def assess(panels,base,trial):
    report={}
    for name,group in panels.items():
        def wins(bank):
            return {t[1] if name in ("arithmetic","bits") else t[0] for t in group if correct(t,bank)}
        a,b=wins(base),wins(trial)
        report[name]=[len(a),len(b),sorted(b-a),sorted(a-b)]
    return report


def gate(rows):
    return len(rows)==len(SEEDS) and all(row["renamed"][2] and row["unseen"][2]
        and not any(v[3] for v in row.values()) for row in rows)


def run(mode,build,model,lib,source,out):
    base,_=audit(build,model,lib,source)
    training,guards,search=derive(base,build,model)
    body,counts=r.payload(build/"slie",model,training,guards)
    panels=groups(training)
    tasks=sum(panels.values(),[])
    check(len(set(map(q.prompt,tasks)))==len(tasks),"duplicate prompts")
    for _,_,a,b in NEW:
        for n in range(65):
            for k in range(n+1):
                check(tuple(a(list(range(n)),k))==tuple(b(n,k)),"new oracle mismatch")
    spec=dict(driver=r.digest(__file__),module=r.digest(slice_repair.__file__),source=r.digest(source/"plan.json"),
              trainer=r.digest(build/"slie-fit-down"),model=r.digest(model),inputs=hashlib.sha256(body).hexdigest(),
              search=search,training=training,guards=guards,counts=counts,panels=panels,seeds=SEEDS,release=False,
              criterion="both seeds gain renamed and unseen with no lost passes anywhere")
    def save(name,data):
        with (out/(name+".json")).open("x") as f:
            json.dump(data,f,allow_nan=False)
    def validate(path,seed,info):
        r.verify(path,info,counts)
        bind(path.read_bytes(),seed,body,spec["model"],info)
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save("plan",spec)
        print("targets",counts,"tasks",len(tasks),flush=True)
        with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as e:
            check(Path(e._lib._name).samefile(lib),"library mismatch")
            original=r.replay(e,0,tasks)
            save("base",original)
            for seed in SEEDS:
                path=out/f"{seed}.slie"
                start=monotonic()
                data=subprocess.check_output([build/"slie-fit-down",model,path,"--seed",str(seed),*r.FLAGS],
                                             input=body,timeout=600)
                info=dict(line.split("\t") for line in data.decode().splitlines())
                validate(path,seed,info)
                save(f"{seed}-fit",dict(info=info,seconds=monotonic()-start))
                slot=e._stage(path,info["adapter_id"],q.BASE,final_down=True)
                try:
                    pair=r.replay(e,slot,tasks)
                    save(str(seed),pair)
                finally:
                    check(e._retire(slot),"retirement failed")
                save(f"{seed}-retired",q.trace(e,0,tasks,4))
                print(seed,assess(panels,original[0],pair[0]),flush=True)
    elif mode!="audit":
        raise ValueError("invalid mode")
    check(r.read(out,"plan")==json.loads(json.dumps(spec)),"changed plan")
    banks=r.read(out,"base")
    r.validate(banks,tasks)
    r.validate([base,{p:banks[0][p] for p in base}],TASKS)
    rows=[]
    for seed in SEEDS:
        validate(out/f"{seed}.slie",seed,r.read(out,f"{seed}-fit")["info"])
        pair=r.read(out,str(seed))
        r.validate(pair,tasks)
        restored=r.read(out,f"{seed}-retired")
        r.validate([banks[0],restored],tasks)
        banks.extend([*pair,restored])
        rows.append(assess(panels,banks[0],pair[0]))
    print("fit traces",r.audit_answers(build/"slie",model,banks),"gate",gate(rows))
    print(rows)


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
