"""Compare first-error supervision with adding an explicit stride target."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import varied_fit as previous
from precision_bank import plan, check, r
from precision_fit import PARENT, divergence, fit
from varied_fit import transfer
from slie_cpp import slice_precision

SOURCE = Path("runs/varied-transfer-01")
TRAINER = previous.previous.TRAINER
FLAGS = [*fit.h.r.FLAGS,"--metal-replay"]


def held():
    for steps in ((3,5,7,9),(2,4,6,8)):
        for step in steps:
            for mode,operation in [("head","Keep the first"),("tail","Keep the final"),
                                   ("drop","Remove the first"),("clip","Remove the final")]:
                for left,right in [("rows","qty"),("tokens","length")]:
                    yield [mode,step,left,right,
                           f"def sublist({left}, {right}):\n    # {operation} {right} items of {left}. "
                           f"Select indices 0, {step}, {2*step}, {3*step}, ... from the result.\n"
                           f"    # Use Python slicing with 0 <= {right} <= len({left}).\n    return"]


def targets(ids,labels,predicted,digit):
    first = divergence(ids,labels,predicted)
    positions = [j for j in range(len(ids),len(labels)) if labels[j]==digit]
    check(len(positions)==1,"ambiguous stride token")
    j = positions[0]
    return first,["fit",digit,*labels[:j]]


def setup():
    source = plan()
    spec = r.read(SOURCE/"plan.json")
    tasks = list(previous.fresh())
    tests = list(held())
    check(spec["tasks"][112:]==tasks and spec["prefix"]==source["prefix"] and
          spec["inputs"][str(PARENT)]==r.t.digest(PARENT) and
          spec["inputs"][os.environ["SLIE_LIBRARY"]]==r.t.digest(os.environ["SLIE_LIBRARY"]),"inputs")
    check(len({x[-1] for x in spec["tasks"]+tests})==240 and not
          {s for t in spec["tasks"] for s in t[2:4]}&{s for t in tests for s in t[2:4]},"overlap")
    banks = {fmt:r.read(SOURCE/f"{fmt}-parent.json")[112:] for fmt in ("int8","fp32")}
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for b in banks.values() for row in b for x in row})
    prompts = [source["prefix"]+t[-1] for t in tasks]
    ids = r.encode(prompts)
    rules = [transfer.specification(t) for t in tasks]
    labels = r.encode([p+rule[0].decode() for p,rule in zip(prompts[32:],rules[32:],strict=True)])
    digits = {}
    for step,piece in zip((3,5,7,9),r.encode(["3","5","7","9"]),strict=True):
        digits[step], = piece
    guards,first,strides,selected,kept = [],[],[],[],[]
    for i,(task,tokens,rule) in enumerate(zip(tasks,ids,rules,strict=True)):
        repair,primary,independent = rule
        lines = {k:transfer.line(b[i],pieces,len(tokens)) for k,b in banks.items()}
        reference = [x[0] for x in banks["fp32"][i]]
        if i<32:
            if all(transfer.verify(*task[2:4],lines["fp32"],fn,limit=64).status=="pass"
                   for fn in (primary,independent)):
                guards.append(["keep-fp32",len(tokens),*tokens,*reference[:-1]])
                kept.append(i)
            continue
        decision = slice_precision.screen(*task[2:4],lines["int8"],repair,primary,independent,
                                          lambda:lines["fp32"])
        if decision.status!="candidate":
            continue
        a,b = targets(tokens,labels[i-32],reference,digits[task[1]])
        first.append(a)
        if a!=b:
            strides.append(b)
        selected.append([i-32,list(decision.witness[:2])])
    count = sum(len(g)-1-g[1] for g in guards)
    check(len(guards)==8 and 0<count<=64 and first and strides and len(first)+len(strides)<=64,"budget")
    bodies = {}
    for arm,rows in (("first",first),("digit",first+strides)):
        body = "".join(" ".join(map(str,row))+"\n" for row in guards+rows).encode()
        check(len(body)<=1<<20,"byte budget")
        bodies[arm] = body
    paths = [__file__,TRAINER,PARENT,r.MODEL,SOURCE/"plan.json",slice_precision.__file__,transfer.__file__,
             *(SOURCE/f"{f}-parent.json" for f in source["formats"])]
    return dict(inputs={str(p):r.t.digest(p) for p in paths},tests=tests,selected=selected,kept=kept,
                rows=count,counts=dict(first=len(first),digit=len(first)+len(strides)),
                recipes={k:sha256(v).hexdigest() for k,v in bodies.items()},
                criterion="gain on both held panels per format without losses on any panel"),bodies


def validate(path,info,body,spec,arm):
    raw = path.read_bytes()
    header = (b"final-down-v1/log2/seed101\nno-loss-stop-v1\nshared-prefix-v1\n"
              b"batch-suffixes-v1\nmetal-tagged-replay-v1\n")
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==spec["inputs"][str(r.MODEL)] and
          raw[56:88]==sha256(header+body).digest() and raw[56:88].hex()==info["recipe_id"] and
          raw[88:120]==PARENT.read_bytes()[-32:] and raw[88:120].hex()==info["parent_id"] and
          raw[-32:]==sha256(raw[:-32]).digest() and raw[-32:].hex()==info["adapter_id"],"identity")
    check(int(info["metal_fp32_rows"])==spec["rows"] and int(info["protected_rows"])==2*spec["rows"]
          and int(info["targets"])==spec["counts"][arm] and info["rank"]=="8"
          and 0<=float(info["max_drift"])<1e-4 and
          0<=float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"metrics")


def run(root,train):
    spec,bodies = setup()
    if train:
        root.mkdir(mode=0o700,exist_ok=False)
        (root/"plan.json").write_text(json.dumps(spec))
    check(spec==r.read(root/"plan.json"),"plan mismatch")
    for arm,body in bodies.items():
        path = root/f"{arm}.slie"
        record = path.with_suffix(".json")
        if train:
            start = monotonic()
            raw = subprocess.check_output([TRAINER,r.MODEL,path,"--seed","101",*FLAGS,
                                          "--parent",PARENT],input=body,timeout=900)
            info = dict(x.split("\t") for x in raw.decode().splitlines())
            record.write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
        result = r.read(record)
        validate(path,result["info"],body,spec,arm)
        print(arm,result,file=sys.stderr,flush=True)
    return spec


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(Path(sys.argv[2]),sys.argv[1]=="fit")
