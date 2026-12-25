"""Continue from a verified training trace without consulting development answers."""
import csv
from hashlib import sha256
import json
import subprocess
import sys
from time import monotonic

import plain_guard_refit as prev
from plain_guard_refit import check, r, TOOL, fit
from plain_residual_fit import partition
from plain_residual_diagnose import diagnose

ROOT = prev.ROOT/"next"
PARENT = prev.ROOT/"child.slie"


def advance(rows,failures):
    bad = {tuple(pair) for pair in failures}
    check(len(bad)==len(failures) and 0<len(bad)<=64,"residual coverage")
    prompts,answers,masks = [],[],[]
    result = []
    for i,j,_,v in rows:
        n = v[0]
        check(0<n and len(v)==n+j+3,"position")
        if j==0:
            check(i==len(prompts),"answer order")
            prompts.append(v[1:n+1])
            answers.append([])
            masks.append([])
        check(i==len(prompts)-1 and len(answers[i])==j and
              prompts[i]+answers[i]==v[1:-2],"prefix")
        train = (i,j) in bad
        masks[i].append(not train)
        answers[i].append(v[-2])
        result.append((i,j,train,v))
    check(sum(t for _,_,t,_ in result)==len(bad),"unknown failure")
    guards,targets = [],[]
    for p,a,m in zip(prompts,answers,masks,strict=True):
        for guard,line in partition(p,a,m):
            (guards if guard else targets).append(line)
    return b"".join(guards+targets),result


def build():
    old,body,rows = prev.build()
    info = prev.validate(old)
    saved = r.read(prev.ROOT/"answers.json")
    check(all(r.t.digest(k)==v for k,v in saved["manifest"].items()),"trace identity")
    with (prev.ROOT/"scores.tsv").open() as f:
        records = [v for v in csv.DictReader(f,delimiter="\t") if v["adapter"]==info["adapter_id"]]
    result = diagnose(rows,records,saved["bank"][:16])
    check(result==r.read(prev.ROOT/"report.json")["diagnosis"],"training diagnosis")
    suffix,updated = advance(rows,result["failures"])
    # Preserve the original cross-format rows, the first two calibration
    # positions, and the new guard inserted immediately before supervision.
    lines = body.splitlines(keepends=True)
    last = next(i for i,v in enumerate(lines) if v.startswith(b"span-at "))-1
    check(last>=21 and all(lines[i].startswith(b"keep-at-int4 ") for i in (19,20,last)),"guards")
    payload = b"".join(lines[:21])+lines[last]+suffix
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    paths = [__file__,TOOL,PARENT,r.MODEL,prev.ROOT/"plan.json",prev.ROOT/"answers.json",
             prev.ROOT/"scores.tsv",prev.ROOT/"report.json","experiments/plain_residual_diagnose.py"]
    plan = dict(inputs={str(p):r.t.digest(p) for p in paths},recipe=sha256(header+payload).hexdigest(),
                targets=result["failures"],positions=old["positions"],
                criterion="All training pairs, exact replay, no historical losses")
    return plan,payload,updated


def validate(plan):
    check(r.read(ROOT/"plan.json")==plan,"plan")
    raw = (ROOT/"child.slie").read_bytes()
    info = r.read(ROOT/"fit.json")["info"]
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and raw[56:88].hex()==info["recipe_id"]==plan["recipe"]
          and raw[88:120]==PARENT.read_bytes()[-32:] and raw[88:120].hex()==info["parent_id"]
          and raw[-32:]==sha256(raw[:-32]).digest() and raw[-32:].hex()==info["adapter_id"],"adapter")
    n = len(plan["targets"])
    expected = dict(rank="28",targets=str(n),protected_rows=str(2*(229-n)),metal_int4_rows=str(115-n),
                    metal_int8_rows="54",metal_fp32_rows="60",target_kv="int4",target_init="1")
    check(all(info[k]==v for k,v in expected.items()) and 0<int(info["steps"])<=24
          and 0<=float(info["max_drift"])<1e-4 and
          0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,payload,_ = build()
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        (ROOT/"plan.json").write_text(json.dumps(plan))
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,ROOT/"child.slie","--seed","101",*fit.FLAGS,
                                       "--target-init","--parent",PARENT],input=payload,timeout=600)
        info = dict(line.split("\t") for line in raw.decode().splitlines())
        (ROOT/"fit.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    print(validate(plan))
