"""Second update with verified decision replay and supervision on residual errors."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import pair_gap_fit as first
from pair_gap_fit import TOOL, fit, r, check
from paired_asymmetric_eval import align, serialize, transfer

ROOT = Path("runs/repair-gap-01")
PARENT = first.ROOT/"child.slie"


def partition(p,a,correct):
    """Group adjacent positions. The trainer's replay rows omit the last target."""
    check(len(p)>0 and len(a)==len(correct)>0 and all(type(v) is bool for v in correct),"mask")
    n = len(p)
    lo = 0
    while lo<len(a):
        hi = lo+1
        while hi<len(a) and correct[hi]==correct[lo]:
            hi += 1
        guard = correct[lo]
        yield guard,serialize(["keep-at-int4" if guard else "span-at",n,n+lo,*p,*a[:hi-int(guard)]])
        lo = hi


def build():
    plan,body = first.build()
    info = first.validate(plan)
    saved = r.read(first.ROOT/"answers.json")
    check(saved["manifest"]["inputs"][str(PARENT)]==r.t.digest(PARENT),"parent bank")
    spec = saved["manifest"]["panel"]
    tasks = spec["tasks"][:16]
    prompts = fit.encode([spec["prefix"]+t[-1] for t in tasks])
    refs = [transfer.specification(t)[0].decode() for t in tasks]
    answers = fit.encode([v if i%2 else v.replace("[:","[0:",1) for i,v in enumerate(refs)])
    decisions = align(body,prompts,answers)
    with (first.ROOT/"scores.tsv").open() as f:
        scores = [v for v in csv.DictReader(f,delimiter="\t") if v["adapter"]==info["adapter_id"]]
    masks = [[] for _ in prompts]
    for k,((i,j,_,v),score) in enumerate(zip(decisions,scores,strict=True)):
        winner = int(score["predicted"])
        check(int(score["row"])==k and int(score["position"])==v[0]+j and
              int(score["target"])==v[-2] and (int(score["rank"])==1)==(winner==v[-2]),"scores")
        direct = [x[0] for x in saved["bank"][i]]
        if direct[:j]==answers[i][:j]:
            check(len(direct)>j and direct[j]==winner,"generation")
        masks[i].append(winner==v[-2])
    check(sum(map(sum,masks))==103 and sum(map(all,masks))==9 and
          all(all(m[:3]) for m in masks),"parent mask")
    guards,targets = list(body.splitlines(keepends=True)[:19]),[]
    for p,a,mask in zip(prompts,answers,masks,strict=True):
        for guard,line in partition(p,a,mask):
            (guards if guard else targets).append(line)
    payload = b"".join(guards+targets)
    paths = [__file__,TOOL,PARENT,first.ROOT/"plan.json",first.ROOT/"answers.json",
             first.ROOT/"scores.tsv",r.MODEL]
    return dict(inputs={str(p):r.t.digest(p) for p in paths},recipe=sha256(fit.HEADER+payload).hexdigest(),
                masks=masks,criterion="8 complete training pairs, zero lost passes vs original and first update"),payload


def validate(plan):
    check(r.read(ROOT/"plan.json")==plan,"manifest")
    info = r.read(ROOT/"fit.json")["info"]
    data = (ROOT/"child.slie").read_bytes()
    check(data[:8]==b"SLIEFFN1" and data[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and data[56:88].hex()==info["recipe_id"]==plan["recipe"]
          and data[88:120]==PARENT.read_bytes()[-32:] and data[88:120].hex()==info["parent_id"]
          and data[-32:]==sha256(data[:-32]).digest() and data[-32:].hex()==info["adapter_id"],"lineage")
    expected = dict(rank="24",target_kv="int4",targets="9",protected_rows="434",
                    metal_int4_rows="103",metal_int8_rows="54",metal_fp32_rows="60")
    check(all(info[k]==v for k,v in expected.items()) and 0<int(info["steps"])<=24
          and 0<=float(info["max_drift"])<1e-4
          and 0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,body = build()
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        (ROOT/"plan.json").write_text(json.dumps(plan))
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,ROOT/"child.slie","--seed","101",*fit.FLAGS,
                                       "--parent",PARENT],input=body,timeout=600)
        info = dict(line.split("\t") for line in raw.decode().splitlines())
        (ROOT/"fit.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    print(validate(plan))
