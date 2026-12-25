"""Calibrate one shared attenuation on development prompts for two independent fits."""
from pathlib import Path
import hashlib
import json
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_repair_replay import f,r,q,check,CONTROL,wins,SEEDS

GRID=(250,500,750,1000)


def verify_scaled(original,scaled,amount,info):
    source=original.read_bytes()
    actual=scaled.read_bytes()
    check(source[:8]==b"SLIEFFN1" and source[88:120]==bytes(32) and
          hashlib.sha256(source[:-32]).digest()==source[-32:],"invalid source")
    x,y,rank,alpha=struct.unpack_from("<IIIf",source,8)
    check(len(source)==152+4*rank*(x+y) and rank==alpha and 0<amount<1000,"wrong extent or scale")
    identifier=source[-32:].hex()
    recipe=hashlib.sha256(f"scale-down-v1/{identifier}/{amount}\n".encode()).digest()
    start=120+4*x*rank
    b=struct.unpack_from(f"<{y*rank}f",source,start)
    factors=struct.pack(f"<{len(b)}f",*(v*amount/1000 for v in b))
    expected=source[:56]+recipe+source[88:start]+factors
    trailer=hashlib.sha256(expected).digest()
    check(actual==expected+trailer,"wrong factors or metadata")
    check(info==dict(adapter_id=trailer.hex(),source_id=identifier,recipe_id=recipe.hex(),
                     strength=str(amount)),"wrong scaling report")


def development(first):
    groups=f.groups(r.read(first,"plan")["training"])
    return {k:groups[k] for k in ("fit","renamed")}


def measure(groups,base,trial):
    row=f.assess(groups,base,trial)
    a,b=wins(base),wins(trial)
    row["controls"]=[len(a),len(b),sorted(b-a),sorted(a-b)]
    return row


def choose(results):
    check(set(results)==set(GRID) and all(set(rows)==set(SEEDS) for rows in results.values()),
          "incomplete development sweep")
    ranked=[]
    for amount,by_seed in results.items():
        rows=list(by_seed.values())
        if any(not row["fit"][2] or any(v[3] for v in row.values()) for row in rows):
            continue
        ranked.append((min(len(row["renamed"][2]) for row in rows),
                       min(len(row["fit"][2]) for row in rows),-amount))
    return -max(ranked)[2] if ranked else 0


def candidate(root,out,amount,seed):
    return (root/f"{seed}.slie",r.read(root,f"{seed}-fit")["info"]["adapter_id"]) if amount==1000 else (
        out/f"{amount}-{seed}.slie",r.read(out,f"{amount}-{seed}-info")["adapter_id"])


def save(out,name,value):
    with (out/(name+".json")).open("x") as file:
        json.dump(value,file,allow_nan=False)


def run(mode,build,model,lib,first,root,out):
    check(mode in ("run","audit"),"invalid mode")
    groups=development(first)
    tasks=sum(groups.values(),[])+CONTROL
    sources={str(seed):r.digest(root/f"{seed}.slie") for seed in SEEDS}
    design=dict(driver=r.digest(__file__),library=r.digest(lib),model=r.digest(model),cli=r.digest(build/"slie"),
                scaler=r.digest(build/"slie-scale-down"),tasks=tasks,seeds=SEEDS,sources=sources,
                grid=GRID,release=False,criterion="no losses, gain on fit for both seeds, maximize worst renamed then worst fit gains then minimize strength")
    old=r.read(root,"base")[0]
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save(out,"plan",design)
        with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as e:
            check(Path(e._lib._name).samefile(lib),"library mismatch")
            base=r.replay(e,0,tasks)
            save(out,"base",base)
            for amount in GRID:
                for seed in SEEDS:
                    key=f"{amount}-{seed}"
                    original=root/f"{seed}.slie"
                    if amount!=1000:
                        path=out/(key+".slie")
                        data=subprocess.check_output([build/"slie-scale-down",model,original,path,str(amount)],
                                                     text=True,timeout=120)
                        info=dict(line.split("\t") for line in data.splitlines())
                        verify_scaled(original,path,amount,info)
                        save(out,key+"-info",info)
                    path,adapter=candidate(root,out,amount,seed)
                    slot=e._stage(path,adapter,q.BASE,final_down=True)
                    try:
                        pair=r.replay(e,slot,tasks)
                        save(out,key,pair)
                    finally:
                        check(e._retire(slot),"retirement failed")
                    print(key,measure(groups,base[0],pair[0]),flush=True)
            save(out,"retired",q.trace(e,0,tasks,4))
    check(r.read(out,"plan")==json.loads(json.dumps(design)),"plan changed")
    banks=r.read(out,"base")
    r.validate(banks,tasks)
    base=banks[0]
    r.validate([base,{p:old[p] for p in base}],tasks)
    results={}
    for amount in GRID:
        results[amount]={}
        for seed in SEEDS:
            key=f"{amount}-{seed}"
            path,adapter=candidate(root,out,amount,seed)
            if amount!=1000:
                verify_scaled(root/f"{seed}.slie",path,amount,r.read(out,key+"-info"))
            else:
                data=path.read_bytes()
                check(hashlib.sha256(data[:-32]).hexdigest()==data[-32:].hex()==adapter,"changed source")
            pair=r.read(out,key)
            r.validate(pair,tasks)
            if amount==1000:
                previous=r.read(root,str(seed))[0]
                r.validate([pair[0],{p:previous[p] for p in base}],tasks)
            banks.extend(pair)
            results[amount][seed]=measure(groups,base,pair[0])
    restored=r.read(out,"retired")
    r.validate([base,restored],tasks)
    count=r.audit_answers(build/"slie",model,[*banks,restored])
    decision=dict(strength=choose(results),results=results,records=count)
    if mode=="run":
        save(out,"selection",decision)
    check(r.read(out,"selection")==json.loads(json.dumps(decision)),"changed selection")
    print("selection",decision["strength"],"records",count)
    return decision["strength"]


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
