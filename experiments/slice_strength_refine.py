"""Second development sweep. Reuse the original criteria and keep the holdout sealed."""
from pathlib import Path
import json
import sys
import subprocess

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import slice_strength as s
from experiments.slice_strength import q,r,check,SEEDS,save

EXTRA=(300,350,400,450)


def run(mode,build,model,lib,first,root,source,out):
    check(mode in ("run","audit"),"invalid mode")
    check(s.run("audit",build,model,lib,first,root,source)==0,"unexpected first decision")
    design=dict(driver=r.digest(__file__),source=r.digest(source/"selection.json"),grid=EXTRA,
                rule="same gate as initial sweep, no holdout feedback",release=False)
    groups=s.development(first)
    tasks=sum(groups.values(),[])+s.CONTROL
    base=r.read(source,"base")[0]
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save(out,"plan",design)
        with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as e:
            check(Path(e._lib._name).samefile(lib),"wrong library")
            for amount in EXTRA:
                for seed in SEEDS:
                    key=f"{amount}-{seed}"
                    original=root/f"{seed}.slie"
                    path=out/(key+".slie")
                    data=subprocess.check_output([build/"slie-scale-down",model,original,path,str(amount)],
                                                 text=True,timeout=120)
                    info=dict(line.split("\t") for line in data.splitlines())
                    s.verify_scaled(original,path,amount,info)
                    save(out,key+"-info",info)
                    slot=e._stage(path,info["adapter_id"],q.BASE,final_down=True)
                    try:
                        pair=r.replay(e,slot,tasks)
                        save(out,key,pair)
                    finally:
                        check(e._retire(slot),"retirement failed")
                    print(key,s.measure(groups,base,pair[0]),flush=True)
            save(out,"retired",q.trace(e,0,tasks,4))
    check(r.read(out,"plan")==json.loads(json.dumps(design)),"changed plan")
    results={}
    banks=[]
    for amount in EXTRA:
        results[amount]={}
        for seed in SEEDS:
            key=f"{amount}-{seed}"
            s.verify_scaled(root/f"{seed}.slie",out/(key+".slie"),amount,r.read(out,key+"-info"))
            pair=r.read(out,key)
            r.validate(pair,tasks)
            banks.extend(pair)
            results[amount][seed]=s.measure(groups,base,pair[0])
    restored=r.read(out,"retired")
    r.validate([base,restored],tasks)
    count=r.audit_answers(build/"slie",model,[*banks,restored])
    # Only the four new candidates can qualify after the first sweep abstained.
    original=s.GRID
    try:
        s.GRID=EXTRA
        choice=s.choose(results)
    finally:
        s.GRID=original
    decision=dict(strength=choice,results=results,records=count)
    if mode=="run":
        save(out,"selection",decision)
    check(r.read(out,"selection")==json.loads(json.dumps(decision)),"changed selection")
    print("refined selection",choice,"records",count)
    return choice


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
