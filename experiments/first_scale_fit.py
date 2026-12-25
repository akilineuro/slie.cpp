"""Matched second update after first-stage attenuation."""
from hashlib import sha256
import subprocess
import sys
from time import monotonic
from first_scale import ROOT as SOURCE, artifact, identity, fit, r, check, save
import plain_guard_refit as control

ROOT = SOURCE/"next"
CHILD = ROOT/"child.slie"


def build():
    old,body,rows = control.build()
    control.validate(old)
    targets = r.read(SOURCE/"targets.json")
    check(all(r.t.digest(p)==v for p,v in targets["inputs"].items()),"teacher provenance")
    check(targets["chosen"]["masks"]==targets["full"]["masks"]==old["masks"],"changed target set")
    path = artifact(r.read(SOURCE/"selection.json")["strength"])
    check(str(path) in targets["inputs"],"scale")
    files = [__file__,control.__file__,control.TOOL,control.ROOT/"plan.json",control.ROOT/"fit.json",
             SOURCE/"targets.json",SOURCE/"selection.json",path,r.MODEL]
    plan = dict(inputs={str(p):r.t.digest(p) for p in files},parent=identity(path),recipe=old["recipe"],
                body=sha256(body).hexdigest(),masks=old["masks"],positions=old["positions"])
    return plan,body,rows,path


def validate(plan):
    check(plan==r.read(ROOT/"plan.json"),"plan")
    info = r.read(ROOT/"fit.json")["info"]
    raw = CHILD.read_bytes()
    check(raw[24:56].hex()==plan["inputs"][str(r.MODEL)] and
          raw[56:88].hex()==info["recipe_id"]==plan["recipe"] and
          raw[88:120].hex()==plan["parent"]==info["parent_id"] and identity(CHILD)==info["adapter_id"],
          "lineage")
    baseline = r.read(control.ROOT/"fit.json")["info"]
    keys = ("rank","targets","steps","protected_rows","metal_int4_rows","metal_int8_rows",
            "metal_fp32_rows","target_kv","target_init")
    check(all(info[k]==baseline[k] for k in keys) and 0<=float(info["max_drift"])<1e-4
          and 0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"matched fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,body,_,path = build()
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
        start = monotonic()
        out = subprocess.check_output([control.TOOL,r.MODEL,CHILD,"--seed","101",*fit.FLAGS,
                                       "--target-init","--parent",path],input=body,timeout=600)
        report = dict(line.split("\t") for line in out.decode().splitlines())
        save(ROOT/"fit.json",dict(seconds=monotonic()-start,info=report))
    print(validate(plan))
