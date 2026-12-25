"""Paired retention test with independent controls outside the protection set."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import slice_repair_fit as f
from experiments.slice_repair_fit import r,check,q,bind,SEEDS
from experiments.analyze_formula import exact
from slie_cpp.bit_witness import check as bitcheck

CONTROL=[
 ((0,2,2,0,0,0),"border","length","breadth","Return the perimeter of a rectangle."),
 ((0,2,2,0,0,0),"rim","w","h","Find the length around all four sides of this rectangular sign."),
 ((0,2,2,0,0,0),"wire","horizontal","vertical","Compute twice the sum of the inputs."),
 ((0,0,0,0,1,0),"surface","width","height","Compute the area of a rectangular panel."),
 ((0,0,0,0,1,0),"grid","rows","columns","Return the number of cells in the grid."),
 ((0,1,1,0,0,0),"stock","old","new","Sum the two counts."),
 ((0,1,-1,0,0,0),"change","ending","starting","Return ending minus starting."),
 ((0,0,0,1,0,1),"squared_norm","x","y","Return the sum of the two squares."),
 ("|","all_tags","head","tail","Return the bitwise union of the masks."),
 ("^","differences","original","updated","Return the bitwise exclusive OR of the two inputs."),
 ("&","agreements","first","second","Keep only the bits set in both masks."),
 ("|","permitted","base","extra","Set each bit present in either integer mask."),
 ("&","intersection","north","south","Return the bitwise AND of the integers."),
 ("^","toggles","past","present","Return the bitwise XOR of the flags.")]


def wins(bank):
    found=set()
    for t in CONTROL:
        coeff,name,left,right,_=t
        raw=bytes.fromhex(bank[q.prompt(t)]["raw"])
        valid=(bitcheck(t,raw).status=="equivalent" if type(coeff) is str else exact(left,right,coeff,raw))
        if valid:
            found.add(name)
    return found


def run(mode,build,model,lib,source,first,out):
    f.run("audit",build,model,lib,source,first)
    base=r.read(first,"base")[0]
    spec=r.read(first,"plan")
    guards=spec["guards"].copy()
    for t in list(r.ARITHMETIC)+list(r.BITS):
        if f.correct(t,base):
            guards[q.prompt(t)]=base[q.prompt(t)]["generated"]
    body,counts=r.payload(build/"slie",model,spec["training"],guards)
    panels=f.groups(spec["training"])
    tasks=sum(panels.values(),[])+CONTROL
    check(len(set(map(q.prompt,tasks)))==len(tasks),"overlap")
    plan=dict(driver=r.digest(__file__),source=r.digest(first/"plan.json"),controls=CONTROL,guards=guards,
              counts=counts,inputs=hashlib.sha256(body).hexdigest(),seeds=SEEDS,release=False,
              gate="both seeds gain renamed and unseen with no loss including external controls")
    def save(name,data):
        with (out/(name+".json")).open("x") as stream:
            json.dump(data,stream,allow_nan=False)
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save("plan",plan)
        print("protected",counts,flush=True)
        with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as e:
            check(Path(e._lib._name).samefile(lib),"library mismatch")
            save("base",r.replay(e,0,tasks))
            for seed in SEEDS:
                old=r.read(first,f"{seed}-fit")["info"]
                slot=e._stage(first/f"{seed}.slie",old["adapter_id"],q.BASE,final_down=True)
                try:
                    save(f"{seed}-old",r.replay(e,slot,CONTROL))
                finally:
                    check(e._retire(slot),"retire old")
                path=out/f"{seed}.slie"
                start=monotonic()
                data=subprocess.check_output([build/"slie-fit-down",model,path,"--seed",str(seed),*r.FLAGS],
                                             input=body,timeout=600)
                info=dict(line.split("\t") for line in data.decode().splitlines())
                r.verify(path,info,counts)
                bind(path.read_bytes(),seed,body,spec["model"],info)
                save(f"{seed}-fit",dict(info=info,seconds=monotonic()-start))
                slot=e._stage(path,info["adapter_id"],q.BASE,final_down=True)
                try:
                    pair=r.replay(e,slot,tasks)
                    save(str(seed),pair)
                finally:
                    check(e._retire(slot),"retire new")
                save(f"{seed}-retired",q.trace(e,0,tasks,4))
                print(seed,f.assess(panels,base,pair[0]),flush=True)
    elif mode!="audit":
        raise ValueError("invalid mode")
    check(r.read(out,"plan")==json.loads(json.dumps(plan)),"changed plan")
    banks=r.read(out,"base")
    r.validate(banks,tasks)
    r.validate([base,{p:banks[0][p] for p in base}],sum(panels.values(),[]))
    baseline=wins(banks[0])
    print("controls",len(baseline))
    results=[]
    for seed in SEEDS:
        path=out/f"{seed}.slie"
        info=r.read(out,f"{seed}-fit")["info"]
        r.verify(path,info,counts)
        bind(path.read_bytes(),seed,body,spec["model"],info)
        old=r.read(out,f"{seed}-old")
        pair=r.read(out,str(seed))
        restored=r.read(out,f"{seed}-retired")
        r.validate(old,CONTROL)
        r.validate(pair,tasks)
        r.validate([banks[0],restored],tasks)
        banks.extend([*old,*pair,restored])
        row=f.assess(panels,base,pair[0])
        for key,bank in (("old",old[0]),("new",pair[0])):
            hit=wins(bank)
            print(seed,key,"gained",sorted(hit-baseline),"lost",sorted(baseline-hit))
        row["external"]=[len(baseline),len(hit),sorted(hit-baseline),sorted(baseline-hit)]
        results.append(row)
    print("replay traces",r.audit_answers(build/"slie",model,banks),"gate",f.gate(results))
    print(results)


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
