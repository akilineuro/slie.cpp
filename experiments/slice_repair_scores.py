"""Score teacher-forced token loss on the identical targets for all four fits."""
from pathlib import Path
import sys
import json
import math
import subprocess
import hashlib

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_repair_replay import r,q,check,CONTROL,wins,SEEDS
from experiments.formula_fit import encode


def labels(build,model,first,second):
    base=r.read(second,"base")[0]
    spec=r.read(first,"plan")
    extra=r.read(second,"plan")
    replay={p:ids for p,ids in extra["guards"].items() if p not in spec["guards"]}
    controls={q.prompt(t):base[q.prompt(t)]["generated"] for t in CONTROL if t[1] in wins(base)}
    train=spec["training"]
    ids=encode(build/"slie",model,[*replay,*controls,*train,*(p+s for p,s in train.items())])
    result=[]
    for p,s in train.items():
        full=ids[p+s]
        check(full[:len(ids[p])]==ids[p],"unaligned training target")
        result.append(("train",p,ids[p],full[len(ids[p]):]))
    for name,group in (("guard",replay),("external",controls)):
        for p,tokens in group.items():
            check(base[p]["generated"]==tokens,"reference changed")
            result.append((name,p,ids[p],tokens))
    return result


def summarize(targets,rows):
    index=0
    stats={}
    check(len(rows)==sum(len(answer) for _,_,_,answer in targets),"wrong score count")
    for i,(name,_,prefix,answer) in enumerate(targets):
        check(answer and prefix,"empty target")
        group=stats.setdefault(name,[])
        for position,target in enumerate(answer,len(prefix)):
            row=rows[index]
            check(row[:3]==[i,position,target] and type(row[3]) is int and row[3]>=0 and
                  math.isfinite(row[4]) and row[4]>=0,"invalid score")
            group.append((row[3]==target,row[4]))
            index+=1
    return {name:dict(tokens=len(v),hits=sum(t for t,_ in v),nll=sum(x for _,x in v)/len(v))
            for name,v in stats.items()}


def run(mode,build,model,first,second,out):
    check(mode in ("run","audit"),"invalid mode")
    targets=labels(build,model,first,second)
    body="".join(" ".join(map(str,(len(x),*x,*y)))+"\n" for _,_,x,y in targets)
    variants={"base":None}
    for seed in SEEDS:
        for name,root in (("original",first),("protected",second)):
            path=root/f"{seed}.slie"
            raw=path.read_bytes()
            check(hashlib.sha256(raw[:-32]).digest()==raw[-32:] and
                  raw[-32:].hex()==r.read(root,f"{seed}-fit")["info"]["adapter_id"],"adapter mismatch")
            variants[f"{name}-{seed}"]=path
    spec=dict(driver=r.digest(__file__),model=r.digest(model),cli=r.digest(build/"slie"),
              variants={k:r.digest(v) if v else None for k,v in variants.items()},
              inputs=hashlib.sha256(body.encode()).hexdigest())
    def save(name,value):
        with (out/(name+".json")).open("x") as stream:
            json.dump(value,stream,allow_nan=False)
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save("plan",spec)
    check(r.read(out,"plan")==spec,"plan mismatch")
    for key,path in variants.items():
        if mode=="run":
            flags=["--final-down",path] if path else []
            data=subprocess.check_output([build/"slie","score",model,"--batch-ids","--details",*flags],
                                         input=body,text=True,timeout=300).splitlines()
            check(data[0]=="row\tposition\ttarget\tpredicted\tnll","unexpected scores")
            rows=[]
            for line in data[1:]:
                i,j,t,p,x=line.split("\t")
                rows.append([int(i),int(j),int(t),int(p),float(x)])
            save(key,rows)
        print(key,summarize(targets,r.read(out,key)),flush=True)


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
