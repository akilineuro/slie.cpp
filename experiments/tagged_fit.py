"""Spread a fixed replay budget across more verified correct prompts."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import activation_fit as prior
from precision_bank import plan, r, check

TRAINER = Path("build-tagged/slie-fit-down")
BASE = Path("runs/activation-fit-01")
SOURCE = prior.old.SOURCE


def choose(grades,excluded):
    remaining = {i for i in range(len(grades)) if i not in excluded}
    selected = []
    def pick(fmt):
        eligible = [i for i in remaining if grades[i][fmt]=="pass"]
        check(bool(eligible),"insufficient verified guards")
        # Prefer prompts without an alternative passing format.
        index = min(eligible,key=lambda i:(list(grades[i].values()).count("pass"),i))
        selected.append([index,fmt])
        remaining.remove(index)
    for fmt in ["int4"]*4+["int8","fp32"]*6:
        pick(fmt)
    return selected


def fresh():
    for step,ordinal in [(3,"third"),(5,"fifth"),(7,"seventh"),(9,"ninth")]:
        for mode,action in [("head","Keep the first"),("tail","Keep the last"),
                            ("drop","Skip the first"),("clip","Remove the last")]:
            for left,right in [("data","size"),("xs","k")]:
                yield [mode,step,left,right,
                    f"def select_rows({left}, {right}):\n    # {action} {right} elements of {left}. "
                    f"Starting at the first remaining element, take every {ordinal} element.\n"
                    f"    # Use slicing. Assume 0 <= {right} <= len({left}).\n    return"]


def setup():
    spec,bodies = prior.old.setup()
    check(r.read(prior.SOURCE/"plan.json")==spec,"training plan")
    source = plan()
    recipe = spec["recipes"]["filtered"]
    prior.validate(BASE/"filtered.slie",bodies["filtered"],recipe["counts"],
                   r.read(BASE/"filtered.json")["info"],spec["model"],spec["parent"])
    scores = list(prior.old.audit(SOURCE))
    selected = choose([x["grades"] for x in scores],recipe["indices"])
    banks = {f:r.read(SOURCE/f"{f}.json") for f in source["formats"]}
    prompts = r.encode([source["prefix"]+source["tasks"][i][-1] for i,_ in selected])
    updates = [line for line in bodies["filtered"].splitlines(keepends=True) if line.startswith(b"fit ")]
    check(len(updates)==22,"target count")
    payloads = {}
    for arm in ("matched","uniform"):
        rows = []
        for (i,fmt),ids in zip(selected,prompts,strict=True):
            answer = banks[fmt][i]["rows"]
            check(len(answer)>=3 and b"\n" not in b"".join(bytes.fromhex(x[1]) for x in answer[:2]),"short guard")
            tag = fmt if arm=="matched" else "int4"
            rows.append(" ".join(map(str,[f"keep-{tag}",len(ids)+1,*ids,answer[0][0],answer[1][0]])).encode()+b"\n")
        payloads[arm] = b"".join(rows+updates)
    tests = list(fresh())
    check(len({x[-1] for x in source["tasks"]+spec["tests"]+tests})==112,"overlap")
    paths = [__file__,TRAINER,prior.__file__,BASE/"filtered.slie",prior.SOURCE/"plan.json"]
    return dict(selected=selected,tests=tests,model=spec["model"],parent=spec["parent"],
                inputs={str(p):r.t.digest(p) for p in paths},
                payloads={k:hashlib.sha256(v).hexdigest() for k,v in payloads.items()},
                criterion="no source or fresh losses and a fresh gain at each precision"),payloads


def validate(path,body,info,spec):
    raw = path.read_bytes()
    header = (b"final-down-v1/log2/seed101\nno-loss-stop-v1\nshared-prefix-v1\n"
              b"batch-suffixes-v1\nmetal-tagged-replay-v1\n")
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==spec["model"] and
          raw[56:88]==hashlib.sha256(header+body).digest() and raw[56:88].hex()==info["recipe_id"] and
          raw[88:120].hex()==spec["parent"]==info["parent_id"] and
          raw[-32:]==hashlib.sha256(raw[:-32]).digest() and raw[-32:].hex()==info["adapter_id"],"identity")
    counts = Counter(x.split()[0][5:].decode() for x in body.splitlines() if x.startswith(b"keep-"))
    check({k:int(v) for k,v in info.items() if k.startswith("metal_")}==
          {f"metal_{fmt}_rows":2*n for fmt,n in counts.items()} and
          info["protected_rows"]=="64" and info["targets"]=="22" and info["rank"]=="8" and
          0<=float(info["max_drift"])<1e-4 and
          0<=float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"metrics")


def run(out,train):
    spec,payloads = setup()
    if train:
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(spec))
    check(r.read(out/"plan.json")==spec,"selection drift")
    for name,body in payloads.items():
        path = out/f"{name}.slie"
        record = path.with_suffix(".json")
        if train:
            start = monotonic()
            raw = subprocess.check_output([TRAINER,r.MODEL,path,"--seed","101",*prior.old.fit.h.r.FLAGS,
                                           "--metal-replay","--parent",prior.old.PARENT],input=body,timeout=900)
            info = dict(x.split("\t") for x in raw.decode().splitlines())
            record.write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
        data = r.read(record)
        validate(path,body,data["info"],spec)
        print(name,data,file=sys.stderr,flush=True)
    return spec


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(Path(sys.argv[2]),sys.argv[1]=="fit")
