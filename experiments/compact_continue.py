"""Train after compression. Only independently verified arithmetic failures are eligible."""
import subprocess
import sys
from hashlib import sha256
from time import monotonic
from compact_math import ROOT, settings, TRAIN, r, check, save, selected, fit, verify
from mix_last_fit import TOOL, identity
import mix_last_fit as earlier
from repair_gap import partition
from second_scale import score, CLI
from paired_asymmetric_eval import serialize
from priority_panel import subset

CHILD = ROOT/"child.slie"


def examples():
    spec,prompts,labels = settings()
    data = r.read(ROOT/"compact.json")
    plan = r.read(ROOT/"plan.json")
    check(plan["spec"]==spec and data["plan"]==r.t.digest(ROOT/"plan.json")
          and all(r.t.digest(p)==v for p,v in plan["inputs"].items()),"training provenance")
    bank = data["bank"][:TRAIN]
    lines,marks = verify(subset(spec,list(range(TRAIN))),bank)
    wrong = [i for i,m in enumerate(marks) if m=="wrong"]
    correct = [i for i,m in enumerate(marks) if m=="pass"]
    answers = fit.encode([labels[i] for i in wrong])
    check(wrong and correct and all(p+a==joined for p,a,joined in zip(
        [prompts[i] for i in wrong],answers,fit.encode([spec["prefix"]+spec["tasks"][i][-1]+labels[i]
        for i in wrong]),strict=True)),"teacher token boundary")
    rows = []
    for i,a in zip(wrong,answers,strict=True):
        p = prompts[i]
        rows.extend([len(p),*p,*a[:j+1],int(t==0)] for j,t in enumerate(a))
    return bank,prompts,correct,wrong,answers,rows


def build(run):
    bank,prompts,correct,wrong,answers,rows = examples()
    parent = selected()
    path = ROOT/"before.tsv"
    passed,_ = score(run,path,dict(parent=parent),rows)
    plan,body,_ = earlier.build()
    earlier.validate(plan)
    source = body.splitlines(keepends=True)
    guards = [v for v in source if v.startswith(b"keep")]
    last, = [v for v in source if v.startswith(b"span-at ")]
    guards.append(last.replace(b"span-at ",b"keep-at-int4 ",1).rsplit(b" ",1)[0]+b"\n")
    count = 232
    for i in correct:
        p = prompts[i]
        trace = [t[0] for t in bank[i]]
        guards.append(serialize(["keep-at-int4",len(p),len(p),*p,*trace[:-1]]))
        count += len(trace)
    cursor = 0
    targets = []
    for i,a in zip(wrong,answers,strict=True):
        mask = passed["parent"][cursor:cursor+len(a)]
        check(not all(mask),"canonical path disagrees with generation")
        for guard,line in partition(prompts[i],a,mask):
            (guards if guard else targets).append(line)
        count += sum(mask)
        cursor += len(a)
    payload = b"".join(guards+targets)
    n = passed["parent"].count(False)
    check(cursor==len(rows) and 0<n<=64 and count<=512 and len(payload)<=2<<20,"training budget")
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    paths = [__file__,parent,TOOL,CLI,r.MODEL,path,ROOT/"plan.json",ROOT/"compact.json",
             earlier.ROOT/"plan.json","experiments/repair_gap.py"]
    manifest = dict(inputs={str(p):r.t.digest(p) for p in paths},wrong=wrong,correct=correct,targets=n,
                    protected=2*count,recipe=sha256(header+payload).hexdigest(),parent=identity(parent))
    return manifest,payload,parent


def validate(plan):
    check(plan==r.read(ROOT/"fit-plan.json"),"fit plan")
    info = r.read(ROOT/"fit.json")["info"]
    raw = CHILD.read_bytes()
    check(raw[24:56].hex()==plan["inputs"][str(r.MODEL)] and
          raw[56:88].hex()==plan["recipe"]==info["recipe_id"] and raw[88:120].hex()==plan["parent"]==
          info["parent_id"] and identity(CHILD)==info["adapter_id"],"candidate identity")
    check(int(info["rank"])==28 and int(info["targets"])==plan["targets"] and
          int(info["protected_rows"])==plan["protected"] and 0<=float(info["max_drift"])<1e-4 and
          0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit quality")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    run = sys.argv[1]=="run"
    if run:
        check(not (ROOT/"before.tsv").exists(),"existing run")
    plan,payload,parent = build(run)
    if run:
        save(ROOT/"fit-plan.json",plan)
        print(plan["targets"],plan["protected"],len(payload),flush=True)
        start = monotonic()
        out = subprocess.check_output([TOOL,r.MODEL,CHILD,"--seed","101",*fit.FLAGS,
                                      "--target-init","--parent",parent],input=payload,timeout=600)
        info = dict(line.split("\t") for line in out.decode().splitlines())
        save(ROOT/"fit.json",dict(seconds=monotonic()-start,info=info))
    print(validate(plan))
