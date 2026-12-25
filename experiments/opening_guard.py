"""Move only the 23 opposite replay windows one position toward the prompt."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import witness_fit as control
from witness_fit import check,r,ROOT,PARENT,TRAINER,FLAGS

OUT = Path("runs/opening-guard-01")


def shift(body):
    rows = body.splitlines(keepends=True)
    check(len(rows)==83 and all(x.startswith(b"fit ") for x in rows[37:]),"unmatched recipe")
    for i in range(14,37):
        tag,start,*ids = rows[i].split()
        check(tag==b"keep-fp32" and len(ids)==int(start)+1 and ids[-2]==b"4269","unexpected opening")
        rows[i] = b" ".join([tag,str(int(start)-1).encode(),*ids[:-1]])+b"\n"
    return b"".join(rows)


def confirmation():
    for t in list(control.held())[:32]+list(control.held())[64:96]:
        yield [*t[:4],t[-1].replace("gather_subset","collect_window")]


def run(train):
    plan,base = control.setup()
    check(plan==r.read(ROOT/"plan.json"),"control drift")
    body = shift(base)
    tests = list(confirmation())
    tasks = plan["tests"]+list(control.tasks())+r.read(control.SOURCE)["tasks"]
    check(len({t[-1] for t in tasks+tests})==928,"confirmation overlap")
    files = [__file__,ROOT/"plan.json",ROOT/"witness.slie"]
    spec = dict(inputs={str(p):r.t.digest(p) for p in files},recipe=sha256(body).hexdigest(),
                tests=tests,criterion="retain all parent passes among 864 prior tasks and all fresh parent passes, gain complete pairs against parent in both confirmation groups at each precision")
    path = OUT/"opening.slie"
    if train:
        OUT.mkdir(mode=0o700,exist_ok=False)
        (OUT/"plan.json").write_text(json.dumps(spec))
        start = monotonic()
        raw = subprocess.check_output([TRAINER,r.MODEL,path,"--seed","101",*FLAGS,
                                       "--parent",PARENT],input=body,timeout=900)
        info = dict(x.split("\t") for x in raw.decode().splitlines())
        (OUT/"record.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    check(spec==r.read(OUT/"plan.json"),"opening plan drift")
    record = r.read(OUT/"record.json")
    info = record["info"]
    raw = path.read_bytes()
    header = (b"final-down-v1/log2/seed101\nno-loss-stop-v1\nshared-prefix-v1\n"
              b"batch-suffixes-v1\nmetal-tagged-replay-v1\n")
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==plan["inputs"][str(r.MODEL)] and
          raw[56:88]==sha256(header+body).digest() and raw[56:88].hex()==info["recipe_id"] and
          raw[88:120]==PARENT.read_bytes()[-32:] and raw[88:120].hex()==info["parent_id"] and
          raw[-32:]==sha256(raw[:-32]).digest() and raw[-32:].hex()==info["adapter_id"],"identity")
    check(info["rank"]=="12" and info["steps"]=="24" and info["targets"]=="46" and
          info["protected_rows"]=="120" and info["metal_fp32_rows"]=="60" and
          0<=float(info["max_drift"])<1e-4 and
          0<=float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    print(record,file=sys.stderr,flush=True)
    return spec


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(sys.argv[1]=="fit")
