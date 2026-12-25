"""Fit only wrong training choices while retaining the two verified calibration guards."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import plain_accumulate as previous
from plain_calibration_fit import base, check, fit, r
from early_residuals import classify
from repair_gap import partition
from paired_asymmetric_eval import align, transfer, verify_scores
from target_init import TOOL

ROOT = Path("runs/plain-residual-01")
SOURCE = previous.ROOT/"both"
PARENT = SOURCE/"child.slie"


def assemble(body,extra,prompts,answers,masks):
    guards = body.splitlines(keepends=True)[:19]
    check(len(guards)==19 and len(extra)==2 and all(x.startswith(b"keep-at-int4 ") for x in extra),
          "inherited replay")
    guards.extend(extra)
    targets = []
    for p,a,mask in zip(prompts,answers,masks,strict=True):
        for guard,line in partition(p,a,mask):
            (guards if guard else targets).append(line)
    check(targets,"no training errors")
    return b"".join(guards+targets)


def build():
    old = r.read(SOURCE/"plan.json")
    check(old["arm"]=="both" and all(r.t.digest(k)==v for k,v in old["inputs"].items()),"frozen parent")
    info = previous.validate(old)
    spec = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    saved = r.read(SOURCE/"answers.json")
    check(all(r.t.digest(k)==v for k,v in saved["manifest"].items()),"generation inputs")
    before,body = base.build()
    base.validate(before)
    probe = r.read(previous.ROOT/"bank.json")
    check(probe["manifest"][str(previous.prior.EARLY/"parent.json")]==r.t.digest(previous.prior.EARLY/"parent.json"),
          "probe traces")
    other = r.read(previous.prior.EARLY/"plan.json")["spec"]
    inputs = fit.encode([other["prefix"]+t[-1] for t in other["tasks"]])
    controls = r.read(previous.prior.EARLY/"parent.json")["bank"]
    extra = previous.protect(inputs,controls,[tuple(v) for v in old["positions"]])
    check(sha256(fit.HEADER+previous.insert(body,extra,2)).hexdigest()==old["recipe"],"parent recipe")
    tasks = spec["tasks"][:16]
    prompts = fit.encode([spec["prefix"]+t[-1] for t in tasks])
    refs = [transfer.specification(t)[0].decode() for t in tasks]
    answers = fit.encode([v if i%2 else v.replace("[:","[0:",1) for i,v in enumerate(refs)])
    decisions = align(body,prompts,answers)
    original = r.read(fit.BASE/"int4.json")
    banks = dict(parent=[original[i] for i in sum(spec["pairs"],[])],child=saved["bank"][:16])
    scores = verify_scores(decisions,banks,info,SOURCE/"scores.tsv")
    with (SOURCE/"scores.tsv").open() as f:
        records = [v for v in csv.DictReader(f,delimiter="\t") if v["adapter"]==info["adapter_id"]]
    residual = classify(decisions,records,banks["child"])
    prior = r.read(previous.ROOT/"crossed.json")["diagnostics"]["both"]
    check(scores==prior["scores"] and residual==prior["residual"] and residual["errors"]==6,"prior results")
    masks = residual["masks"]
    payload = assemble(body,extra.splitlines(keepends=True),prompts,answers,masks)
    rows = [(i,j,not masks[i][j],v) for i,j,_,v in decisions]
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    paths = [__file__,TOOL,PARENT,r.MODEL,SOURCE/"answers.json",SOURCE/"scores.tsv",
             SOURCE/"plan.json",previous.ROOT/"crossed.json","experiments/repair_gap.py"]
    plan = dict(inputs={str(p):r.t.digest(p) for p in paths},recipe=sha256(header+payload).hexdigest(),
                masks=masks,criterion="All training pairs, exact controls, no losses vs either ancestor")
    return plan,payload,rows


def validate(plan):
    check(r.read(ROOT/"plan.json")==plan,"manifest")
    info = r.read(ROOT/"fit.json")["info"]
    raw = (ROOT/"child.slie").read_bytes()
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and raw[56:88].hex()==info["recipe_id"]==plan["recipe"]
          and raw[88:120]==PARENT.read_bytes()[-32:] and raw[88:120].hex()==info["parent_id"]
          and raw[-32:]==sha256(raw[:-32]).digest() and raw[-32:].hex()==info["adapter_id"],"adapter")
    expected = dict(rank="24",targets="6",protected_rows="444",metal_int4_rows="108",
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
