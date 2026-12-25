"""One residual train decision, preserving all mixed successes and three bank guards."""
import csv
from functools import cache
from hashlib import sha256
import subprocess
import sys
from time import monotonic
from repair_mix import ROOT as SOURCE, artifact, identity, r, check, save
from repair_strength import SOURCE as SECOND
from balanced_fit import ROOT as BANK, protect
from plain_residual_diagnose import diagnose
import plain_last_fit as prior
from plain_last_fit import fit, TOOL

ROOT = SOURCE/"last"


@cache
def selected_parent():
    """Resolve the archived fit only when a replay actually needs it."""
    return artifact(r.read(SOURCE / "selection.json")["chosen"])


FULL = ROOT/"child.slie"


def build():
    old,body,rows = prior.build()
    prior.validate(old)
    selection = r.read(SOURCE/"selection.json")
    check(selection["artifacts"][str(selection["chosen"])]==r.t.digest(selected_parent()) and
          selection["trace"]==r.t.digest(SOURCE/"scores.tsv"),"frozen selection")
    with (SOURCE/"scores.tsv").open() as f:
        records = [v for v in csv.DictReader(f,delimiter="\t") if v["adapter"]==identity(selected_parent())]
    data = r.read(SOURCE/"answers.json")
    check(all(r.t.digest(k)==v for k,v in data["inputs"].items()),"mixed inputs")
    result = diagnose(rows,records,data["bank"][:16])
    check(result["failures"]==old["targets"]==[[3,4]],"same residual")
    spec = r.read(BANK/"plan.json")["spec"]
    ids = r.read(BANK/"retention.json")["ids"]
    parent = r.read(BANK/"parent.json")["bank"]
    source = SECOND/"second/plan.json"
    plan = r.read(source)
    check(all(r.t.digest(p)==v for p,v in plan["inputs"].items()),"bank provenance")
    positions = list(map(tuple,plan["positions"]))
    check(len(positions)==3 and all(parent[i]==data["bank"][272+ids.index(i)] for i,j in positions),"retained guards")
    prompts = fit.encode([spec["prefix"]+t[-1] for t in spec["tasks"]])
    cut = body.index(b"span-at ")
    payload = body[:cut]+protect(prompts,parent,positions)+body[cut:]
    files = [__file__,selected_parent(),source,SOURCE/"scores.tsv",SOURCE/"answers.json",SOURCE/"selection.json",
             prior.ROOT/"plan.json",prior.ROOT/"fit.json",TOOL,r.MODEL]
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    return dict(inputs={str(p):r.t.digest(p) for p in files},recipe=sha256(header+payload).hexdigest(),
                targets=result["failures"],positions=plan["positions"]),payload,rows


def validate(plan):
    check(plan==r.read(ROOT/"plan.json"),"plan")
    info = r.read(ROOT/"fit.json")["info"]
    raw = FULL.read_bytes()
    check(identity(FULL)==info["adapter_id"] and raw[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and raw[56:88].hex()==info["recipe_id"]==plan["recipe"]
          and raw[88:120].hex()==info["parent_id"]==identity(selected_parent()),"lineage")
    expected = dict(rank="32",targets="1",protected_rows="462",metal_int4_rows="117",
                    metal_int8_rows="54",metal_fp32_rows="60",target_kv="int4",target_init="1")
    check(all(info[k]==v for k,v in expected.items()) and 0<int(info["steps"])<=24 and
          0<=float(info["max_drift"])<1e-4 and 0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,body,_ = build()
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
        start = monotonic()
        out = subprocess.check_output([TOOL,r.MODEL,FULL,"--seed","101",*fit.FLAGS,
                                      "--target-init","--parent",selected_parent()],input=body,timeout=600)
        info = dict(line.split("\t") for line in out.decode().splitlines())
        save(ROOT/"fit.json",dict(seconds=monotonic()-start,info=info))
    print(validate(plan))
