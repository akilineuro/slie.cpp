"""Learn only from model-produced list transformations with independent index checks."""
from pathlib import Path
import hashlib
import json
import sys
import subprocess
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_holdout import ARITHMETIC,BITS
from experiments.membership_code import q,check,digest,payload,verify,audit_answers
from slie_cpp import slice_checks

# Operation names are never shown to the model.
SPECS=(
 ("drop_tail","Discard the last K entries.","Keep everything except the final K records."),
 ("tail","Take the last K entries.","Keep precisely the final K records in order."),
 ("left","Move the first K entries to the end.","Send the leading K records behind the rest, preserving order within both groups."),
 ("right","Move the last K entries to the front.","Put the final K records before all earlier ones without reversing either group."),
 ("reverse_head","Reverse the first K entries and leave the rest alone.","Flip only the leading block of K records in place order, keeping the remaining records unchanged."),
 ("reverse_tail","Reverse only the last K entries.","Keep the beginning unchanged and append the final K records in reverse order."),
 ("skip","Drop the first K entries then take every other item starting with the first remaining one.","From position K inclusive, keep alternate records starting there."),
 ("back","Return the first K entries in reverse order.","Read the leading K records backwards and omit the rest."),
 ("stride","From the first K entries, keep positions 0, 2, 4 and so on.","Keep even zero-based positions strictly below K."),
 ("flip","Drop the first K entries and reverse what remains.","Read backwards from the end through index K inclusive, returning nothing if K equals the length."))
NAMES=(
 ("fit","items","k","transform"),
 ("primary","events","count","rearrange"),
 ("confirmation","tiles","size","layout"))
SEEDS=(None,19,43,71)


def oracle(op,n,k):
    # Direct index maps, independent of Python slicing.
    indices=range(n)
    if op=="drop_tail": return tuple(i for i in indices if i+k<n)
    if op=="tail": return tuple(i for i in indices if i+k>=n)
    if op=="left": return tuple((i+k)%n for i in indices)
    if op=="right": return tuple((i-k)%n for i in indices)
    if op=="reverse_head": return tuple(k-1-i if i<k else i for i in indices)
    if op=="reverse_tail": return tuple(i if i<n-k else 2*n-k-1-i for i in indices)
    if op=="skip": return tuple(i for i in indices if i>=k and (i-k)%2==0)
    if op=="back": return tuple(k-i-1 for i in range(k))
    if op=="stride": return tuple(i for i in indices if i<k and i%2==0)
    if op=="flip": return tuple(n-1-i for i in range(n-k))
    raise ValueError("unknown operation")


def panel(split):
    _,left,right,name=next(row for row in NAMES if row[0]==split)
    tasks=[]
    for op,one,two in SPECS:
        desc=(one if split!="confirmation" else two).replace(" K",f" {right}")
        desc+=f" Use list slicing on {left}. 0 <= {right} <= len({left})."
        tasks.append((op,name,left,right,desc))
    return tasks


def hint(t):
    op,_,left,right,_=t
    examples=[]
    for n,k in ((4,0),(5,2)):
        examples.append(f"{left}={list(range(n))}, {right}={k} gives {list(oracle(op,n,k))}.")
    return q.prompt((*t[:-1],t[-1]+" "+" ".join(examples)))


def verdict(t,row):
    return slice_checks.verify(t[2],t[3],bytes.fromhex(row["raw"]),lambda n,k:oracle(t[0],n,k))


class Sampler:
    def __init__(self,engine,seed):
        self.engine=engine
        self.seed=seed

    def _submit(self,slot,prompt,count):
        return self.engine._submit(slot,prompt,count,temperature=.75,seed=self.seed)

    def __getattr__(self,name):
        return getattr(self.engine,name)


def replay(engine,slot,tasks,render=q.prompt):
    pair=[q.trace(engine,slot,tasks,4,render=render),q.trace(engine,slot,tasks[::-1],1,render=render)]
    validate(pair,tasks)
    return pair


def validate(pair,tasks):
    a,b=pair
    check(a.keys()==b.keys()==set(map(q.prompt,tasks)),"missing cases")
    check(all(a[p][k]==b[p][k] for p in a for k in ("raw","generated")),"unstable replay")


def examples(original,attempts):
    train,guards={},{}
    for t in panel("fit"):
        p=q.prompt(t)
        v=verdict(t,original[p])
        if v.status=="pass":
            guards[p]=original[p]["generated"]
        if v.status!="wrong":
            continue
        for trial in attempts:
            if verdict(t,trial[p]).status=="pass":
                train[p]=bytes.fromhex(trial[p]["raw"]).split(b"\n")[0].decode()+"\n"
                break
    return train,guards


def tasks():
    return [t for s,*_ in NAMES for t in panel(s)]+list(ARITHMETIC)+list(BITS)


def spec(build,model,lib):
    return dict(driver=digest(__file__),checker=digest(slice_checks.__file__),model=digest(model),
                library=digest(lib),cli=digest(build/"slie"),trainer=digest(build/"slie-fit-down"),
                trace=digest(q.__file__),tasks=tasks(),hints=[hint(t) for t in panel("fit")],
                seeds=SEEDS,limit=32,release=False,
                gate="positive gains on both transfer panels, no loss on any panel")


def run(build,model,out):
    out.mkdir(mode=0o700,exist_ok=False)
    def save(name,record):
        (out/(name+".json")).write_text(json.dumps(record,allow_nan=False))
    with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as engine:
        save("plan",spec(build,model,engine._lib._name))
        base=replay(engine,0,tasks())
        save("base",base)
        print("base",audit_answers(build/"slie",model,base),flush=True)
        attempts=[]
        for i,seed in enumerate(SEEDS):
            pair=replay(engine if seed is None else Sampler(engine,seed),0,panel("fit"),hint)
            save(f"sample-{i}",pair)
            print("sample",i,audit_answers(build/"slie",model,pair),flush=True)
            attempts.append(pair[0])
        train,guards=examples(base[0],attempts)
        print("verified repairs",len(train),"guards",len(guards),flush=True)
        if not train:
            return
        body,counts=payload(build/"slie",model,train,guards)
        path=out/"candidate.slie"
        start=time.monotonic()
        data=subprocess.check_output([build/"slie-fit-down",model,path,"--seed","42",
            "--share-prefix","--batch-suffixes","--no-loss-stop"],input=body,timeout=600)
        info=dict(r.split("\t") for r in data.decode().splitlines())
        verify(path,info,counts)
        save("fit",dict(info=info,counts=counts,seconds=time.monotonic()-start,
                        input_digest=hashlib.sha256(body).hexdigest()))
        print(info,flush=True)
        slot=engine._stage(path,info["adapter_id"],q.BASE,final_down=True)
        try:
            candidate=replay(engine,slot,tasks())
            save("candidate",candidate)
            print("candidate",audit_answers(build/"slie",model,candidate),flush=True)
        finally:
            check(engine._retire(slot),"retire failed")
        restored=q.trace(engine,0,tasks(),4)
        validate([base[0],restored],tasks())
        save("retired",restored)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
