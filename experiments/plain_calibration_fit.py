"""Compare the paired objective with ordinary NLL using the same executable and rows."""
import json
from hashlib import sha256
import subprocess
import sys
from time import monotonic

from plain_risk import ROOT, EARLY, PARENT, collect, base, fit, r, check
from early_target import insert
from pair_gap_fit import TOOL
from paired_start import serialize

MATCHED = EARLY/"round2"


def protect(prompts,bank,positions):
    check(positions and len(set(positions))==len(positions),"duplicate replay")
    lines = []
    for i,j in positions:
        check(0<=i<len(prompts)==len(bank) and 0<=j<len(bank[i]),"replay index")
        p = prompts[i]
        lines.append(serialize(["keep-at-int4",len(p),len(p)+j,*p,*[t[0] for t in bank[i][:j]]]))
    return b"".join(lines)


def build(calibration,arm):
    decision,_,prompts,banks,body = calibration
    check(arm in ("matched","selected"),"arm")
    ref = r.read(MATCHED/"fit-plan.json")
    check(ref["inputs"][str(TOOL)]==r.t.digest(TOOL),"same trainer")
    if arm=="matched":
        # The earlier trainer wrote the first three rows before the next two.
        first = r.read(EARLY/"fit-plan.json")["positions"]
        positions = [(i,j) for i,j,_,_ in first+[v for v in ref["positions"] if v not in first]]
    else:
        positions = list(decision.positions)
    guards = protect(prompts,banks["parent"],positions)
    payload = insert(body,guards,len(positions))
    if arm=="matched":
        header = fit.HEADER.replace(b"shared-prefix-v1",b"paired-windows-v1\nshared-prefix-v1")
        check(sha256(header+payload).hexdigest()==ref["recipe"],"matched recipe")
    paths = [__file__,TOOL,PARENT,r.MODEL,ROOT/"risk.json",ROOT/"bank.json",base.ROOT/"fit.json",
             MATCHED/"fit-plan.json",EARLY/"fit-plan.json"]
    return dict(arm=arm,positions=[list(p) for p in positions],inputs={str(p):r.t.digest(p) for p in paths},
                recipe=sha256(fit.HEADER+payload).hexdigest()),payload


def validate(plan):
    folder = ROOT/plan["arm"]
    check(r.read(folder/"plan.json")==plan,"plan")
    raw = (folder/"child.slie").read_bytes()
    info = r.read(folder/"fit.json")["info"]
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and raw[56:88].hex()==info["recipe_id"]==plan["recipe"]
          and raw[88:120]==PARENT.read_bytes()[-32:] and raw[88:120].hex()==info["parent_id"]
          and raw[-32:]==sha256(raw[:-32]).digest() and raw[-32:].hex()==info["adapter_id"],"adapter")
    ref = r.read(base.ROOT/"fit.json")["info"]
    n = len(plan["positions"])
    check(all(info[k]==ref[k] for k in ("rank","targets","target_kv","initial_nll","steps",
          "metal_int8_rows","metal_fp32_rows","shared_prefix")) and "window_pairs" not in info,"conditions")
    check(int(info["protected_rows"])==356+2*n and int(info["metal_int4_rows"])==64+n
          and 0<=float(info["max_drift"])<1e-4 and
          0<float(info["training_nll"])<float(info["initial_nll"]),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    calibration = collect(False)
    for arm in ("matched","selected"):
        if arm=="selected" and calibration[0].stable:
            continue
        plan,payload = build(calibration,arm)
        folder = ROOT/arm
        if sys.argv[1]=="run":
            folder.mkdir(mode=0o700)
            (folder/"plan.json").write_text(json.dumps(plan))
            start = monotonic()
            raw = subprocess.check_output([TOOL,r.MODEL,folder/"child.slie","--seed","101",*fit.FLAGS,
                                           "--parent",PARENT],input=payload,timeout=600)
            info = dict(line.split("\t") for line in raw.decode().splitlines())
            (folder/"fit.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
        print(arm,validate(plan),flush=True)
