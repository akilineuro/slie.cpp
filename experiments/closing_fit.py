"""Replace numeric stride supervision with the verified token after the stride."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numeric_fit as base
from numeric_fit import check, r, transfer

CONTROL = Path("runs/numeric-fit-01")


def fresh():
    for step in (3,5,7,9,2,4,6,8):
        for mode,operation in [("head","Retain the first"),("tail","Retain the last"),
                               ("drop","Skip the first"),("clip","Exclude the last")]:
            yield [mode,step,"samples","num",
                f"def thin(samples, num):\n    # {operation} num values from samples. "
                f"Use list slicing to take offsets 0, {step}, {2*step}, ... of this intermediate list.\n"
                f"    # Assume 0 <= num <= len(samples).\n    return"]


def replace_target(line,labels,closing):
    kind,digit,*prefix = line.split()
    check(kind==b"fit" and list(map(int,prefix+[digit]))==labels[:-1]
          and labels[-1]==closing,"unexpected closing target")
    return b" ".join([kind,str(closing).encode(),*prefix,digit])+b"\n"


def setup():
    spec,bodies = base.setup()
    check(spec==r.read(CONTROL/"plan.json"),"control drift")
    for name,body in bodies.items():
        base.validate(CONTROL/f"{name}.slie",r.read(CONTROL/f"{name}.json")["info"],body,spec,name)
    source = r.read(base.SOURCE/"plan.json")
    tasks = source["tasks"][144:]
    tests = list(fresh())
    check(len({t[-1] for t in tests+source["tasks"]+spec["tests"]})==272,"overlap")
    labels = r.encode([source["prefix"]+t[-1]+transfer.specification(t)[0].decode() for t in tasks])
    (closing,), = r.encode(["]\n"])
    check(len(tasks)==32 and bodies["digit"].startswith(bodies["first"]),"counts")
    extras = bodies["digit"][len(bodies["first"]):].splitlines()
    body = bodies["first"]+b"".join(replace_target(line,label,closing)
                                    for line,label in zip(extras,labels,strict=True))
    check(len(body)<=1<<20,"payload budget")
    return dict(inputs={str(p):r.t.digest(p) for p in (__file__,base.__file__,CONTROL/"plan.json")},
                digest=hashlib.sha256(body).hexdigest(),closing=closing,tests=tests,
                criterion="fresh gains per format without loss on any panel"),spec,body


def run(out,train):
    experiment,control,body = setup()
    path = out/"close.slie"
    if train:
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(experiment))
        start = monotonic()
        raw = subprocess.check_output([base.TRAINER,r.MODEL,path,"--seed","101",*base.FLAGS,
                                       "--parent",base.PARENT],input=body,timeout=900)
        info = dict(x.split("\t") for x in raw.decode().splitlines())
        (out/"close.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    check(experiment==r.read(out/"plan.json"),"plan mismatch")
    record = r.read(out/"close.json")
    base.validate(path,record["info"],body,control,"digit")
    print(record,file=sys.stderr,flush=True)
    return experiment


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(Path(sys.argv[2]),sys.argv[1]=="fit")
