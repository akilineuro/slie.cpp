"""Third update on the verified remaining stride errors, preserving every other choice."""
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import monotonic

import target_init as prior
from target_init import TOOL, baseline, fit, r, check
from repair_gap_eval import reconstruct,metrics,score_rows,first,transfer

ROOT = Path("runs/stride-update-01")
PARENT = prior.ROOT/"child.slie"


def select(rows,table):
    check(len(rows)==112 and set(table)==set(range(112)),"incomplete scores")
    masks = [[] for _ in range(16)]
    for k,(i,j,_,v) in enumerate(rows):
        check(0<=i<16 and len(masks[i])==j and table[k][0]>=1,"decision index")
        ok = table[k][0]==1
        if not ok:
            check(i%2==1 and j==4 and v[-2] in range(17,25),"unexpected residual error")
        masks[i].append(ok)
    check([len(m) for m in masks]==[8,6]*8 and sum(map(sum,masks))==109,"mask coverage")
    return masks


def build():
    old,body = prior.build()
    info = prior.validate(old)
    sample = r.read(prior.ROOT/"answers.json")
    spec = sample["manifest"]["panel"]
    check(sample["manifest"]["inputs"][str(PARENT)]==r.t.digest(PARENT),"parent bank")
    tasks = spec["tasks"][:16]
    prompts = fit.encode([spec["prefix"]+t[-1] for t in tasks])
    refs = [transfer.specification(t)[0].decode() for t in tasks]
    answers = fit.encode([v if i%2 else v.replace("[:","[0:",1) for i,v in enumerate(refs)])
    rows = reconstruct(body.splitlines()[19:],prompts,answers,old["masks"])
    paths = dict(parent=prior.PARENT,child=PARENT)
    banks = dict(parent=r.read(first.ROOT/"answers.json")["bank"],child=sample["bank"])
    scores = score_rows(prior.ROOT/"scores.tsv",rows,paths,banks,False)
    check(metrics(rows,scores,info)==r.read(prior.ROOT/"report.json")["scores"],"prior score audit")
    masks = select(rows,scores["child"])
    guards,targets = list(body.splitlines(keepends=True)[:19]),[]
    for i,(p,a,m) in enumerate(zip(prompts,answers,masks,strict=True)):
        direct = [t[0] for t in sample["bank"][i]]
        if all(m):
            check(direct==a,"unexpected protected line")
        else:
            check(direct[:4]==a[:4] and direct[4]!=a[4],"direct stride failure")
        for guard,line in baseline.partition(p,a,m):
            (guards if guard else targets).append(line)
    payload = b"".join(guards+targets)
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    files = [__file__,TOOL,PARENT,r.MODEL,prior.ROOT/"plan.json",prior.ROOT/"answers.json",
             prior.ROOT/"scores.tsv",prior.ROOT/"report.json"]
    plan = dict(inputs={str(p):r.t.digest(p) for p in files},masks=masks,
                recipe=sha256(header+payload).hexdigest(),
                criterion="All eight training pairs, no changed protected lines or lost passes against any ancestor")
    return plan,payload,[(i,j,not masks[i][j],v) for i,j,_,v in rows]


def validate(plan):
    check(r.read(ROOT/"plan.json")==plan,"manifest")
    info = r.read(ROOT/"fit.json")["info"]
    data = (ROOT/"child.slie").read_bytes()
    check(data[:8]==b"SLIEFFN1" and data[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and data[56:88].hex()==plan["recipe"]==info["recipe_id"]
          and data[88:120]==PARENT.read_bytes()[-32:] and data[88:120].hex()==info["parent_id"]
          and data[-32:]==sha256(data[:-32]).digest() and data[-32:].hex()==info["adapter_id"],"lineage")
    expected = dict(rank="28",targets="3",target_init="1",protected_rows="446",metal_int4_rows="109",
                    metal_int8_rows="54",metal_fp32_rows="60",target_kv="int4")
    check(all(info[k]==v for k,v in expected.items()) and 0<int(info["steps"])<=24
          and 0<=float(info["max_drift"])<1e-4
          and 0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,body,_ = build()
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        (ROOT/"plan.json").write_text(json.dumps(plan))
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,ROOT/"child.slie","--seed","101",*fit.FLAGS,
                                       "--target-init","--parent",PARENT],input=body,timeout=600)
        info = dict(line.split("\t") for line in raw.decode().splitlines())
        (ROOT/"fit.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    print(validate(plan))
