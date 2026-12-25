"""Augment the same replay examples with final SwiGLU inputs from Metal INT4."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import precision_fit as old
from precision_bank import r,check

TRAINER = Path("build-activation/slie-fit-down")
SOURCE = Path("runs/precision-fit-01")


def validate(path,body,counts,info,model,parent):
    raw = path.read_bytes()
    prefix = (b"final-down-v1/log2/seed101\nno-loss-stop-v1\nshared-prefix-v1\n"
              b"batch-suffixes-v1\nmetal-int4-replay-v1\n")
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==model and
          hashlib.sha256(prefix+body).digest()==raw[56:88] and raw[56:88].hex()==info["recipe_id"] and
          raw[88:120].hex()==parent==info["parent_id"] and
          hashlib.sha256(raw[:-32]).digest()==raw[-32:] and raw[-32:].hex()==info["adapter_id"],
          "adapter identity")
    check(int(info["rank"])==8 and int(info["targets"])==counts["span"] and
          int(info["protected_rows"])==2*counts["keep"] and int(info["metal_int4_rows"])==counts["keep"]
          and 0<=float(info["max_drift"])<1e-4 and
          0<=float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit metrics")


def run(out,train):
    spec,bodies = old.setup()
    check(r.read(SOURCE/"plan.json")==spec,"selection drift")
    paths = [__file__,TRAINER,SOURCE/"plan.json"]
    manifest = dict(inputs={str(p):r.t.digest(p) for p in paths},
                    criterion="preserve all four INT4 guards and gain without loss on held prompts in every format")
    if train:
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(manifest))
    check(r.read(out/"plan.json")==manifest,"activation plan")
    for name,body in bodies.items():
        counts = spec["recipes"][name]["counts"]
        control = r.read(SOURCE/f"{name}.json")["info"]
        old.fit.validate(SOURCE/f"{name}.slie",101,body,counts,control,spec["parent"],spec["model"],2)
        path = out/f"{name}.slie"
        record = path.with_suffix(".json")
        if train:
            start = monotonic()
            raw = subprocess.check_output([TRAINER,r.MODEL,path,"--seed","101",*old.fit.h.r.FLAGS,
                                           "--metal-int4-replay","--parent",old.PARENT],input=body,timeout=900)
            info = dict(x.split("\t") for x in raw.decode().splitlines())
            record.write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
        data = r.read(record)
        info = data["info"]
        validate(path,body,counts,info,spec["model"],spec["parent"])
        check(all(info[k]==control[k] for k in ("targets","processed_tokens","shared_prefix","initial_nll")),
              "control mismatch")
        print(name,data["seconds"],info["training_nll"],file=sys.stderr,flush=True)


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(Path(sys.argv[2]),sys.argv[1]=="fit")
