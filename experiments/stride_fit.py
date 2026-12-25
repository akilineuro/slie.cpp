"""Fit successive verified slice repairs in bounded final-down updates."""
import json
import hashlib
from pathlib import Path
import subprocess
import sys
import time

from slice_screen_edits import run,r,h,check,SCREENS,decode,vocabulary,slice_checks,search
from experiments.slice_repair_fit import encode

SOURCE = Path("runs/slice-screen-01")
FIT = r.BUILD/"slie-fit-down"


def derive():
    spec = run.plan()
    check(r.read(SOURCE/"plan.json")==spec,"screen inputs")
    base = r.read(SOURCE/"base.json")
    pieces = vocabulary(r.BUILD/"slie",r.MODEL,{t for row in base for t,_,_ in row})
    refs = {name:(a,b) for name,_,a,b in h.OPERATIONS}
    guards,targets = {},{}
    for (name,left,right,p),row in zip(spec["tasks"],base,strict=True):
        public,private = refs[name]
        examples = tuple((n,k,tuple(public(list(range(n)),k))) for n,k in SCREENS["edges"])
        raw = decode(row,pieces)
        def grade(line):
            return slice_checks.verify(left,right,line,lambda n,k:tuple(private(n,k)),limit=64).status
        if grade(raw)=="pass":
            guards[p] = [t for t,_,_ in row]
        line,_ = search(left,right,raw,examples)
        if line:
            check(grade(raw)=="wrong" and grade(line)=="pass","unverified repair")
            targets[p] = line.decode()
    check(len(guards)==3 and len(targets)==12 and not guards.keys()&targets.keys(),"coverage")
    return guards,targets


def batches(guards,targets):
    ids = encode(r.BUILD/"slie",r.MODEL,[*targets,*(p+line for p,line in targets.items())])
    keep = dict(guards)
    for index in range(2):
        group = dict(list(targets.items())[index::2])
        body,counts = h.r.payload(r.BUILD/"slie",r.MODEL,group,keep)
        yield body,counts
        for p,line in group.items():
            keep[p] = ids[p+line][len(ids[p]):]


def validate(path,seed,body,counts,info,parent,model,stage):
    raw = path.read_bytes()
    prefix = (f"final-down-v1/log2/seed{seed}\nno-loss-stop-v1\n"
              "shared-prefix-v1\nbatch-suffixes-v1\n").encode()
    recipe = hashlib.sha256(prefix+body).digest()
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==model and
          raw[56:88]==recipe and recipe.hex()==info["recipe_id"] and
          raw[88:120].hex()==parent==info["parent_id"] and
          hashlib.sha256(raw[:-32]).digest()==raw[-32:] and raw[-32:].hex()==info["adapter_id"],
          "adapter identity")
    check(int(info["rank"])==stage*4 and int(info["targets"])==counts["span"] and
          int(info["protected_rows"])==counts["keep"] and 0<=float(info["max_drift"])<1e-4 and
          0<=float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit metrics")


def fit(root,train):
    guards,targets = derive()
    data = list(batches(guards,targets))
    spec = dict(guards=guards,targets=targets,seeds=list(h.SEEDS),model=r.t.digest(r.MODEL),
                inputs={str(p):r.t.digest(p) for p in (FIT,__file__,SOURCE/"base.json",SOURCE/"plan.json")},
                batches=[dict(counts=c,digest=hashlib.sha256(b).hexdigest()) for b,c in data],
                criterion="both final fits gain on renamed and new operations with no losses on any panel")
    if train:
        root.mkdir(mode=0o700,exist_ok=False)
        (root/"plan.json").write_text(json.dumps(spec))
    check(r.read(root/"plan.json")==spec,"fit inputs")
    for seed in h.SEEDS:
        parent = h.q.BASE
        for stage,(body,counts) in enumerate(data,1):
            path = root/f"{seed}-{stage}.slie"
            record = path.with_suffix(".json")
            if train:
                args = [] if stage==1 else ["--parent",root/f"{seed}-1.slie"]
                start = time.monotonic()
                log = subprocess.check_output([FIT,r.MODEL,path,"--seed",str(seed),*h.r.FLAGS,*args],
                                              input=body,timeout=600)
                info = dict(line.split("\t") for line in log.decode().splitlines())
                record.write_text(json.dumps(dict(info=info,seconds=time.monotonic()-start)))
            info = r.read(record)["info"]
            validate(path,seed,body,counts,info,parent,spec["model"],stage)
            parent = info["adapter_id"]
            print(seed,stage,info["training_nll"],flush=True)
    return spec


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    fit(Path(sys.argv[2]),sys.argv[1]=="fit")
