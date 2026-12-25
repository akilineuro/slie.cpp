"""Train one first-divergence update per selection policy on the same parent."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import monotonic

import stride_fit as fit
from precision_bank import plan, ARMS, check, r
from audit_precision_bank import audit, specification

SOURCE = Path("runs/precision-bank-01")
TRAINER = Path("build-private/slie-fit-down")
PARENT = ARMS[101]


def held():
    for step,ordinal in [(3,"third"),(5,"fifth"),(7,"seventh"),(9,"ninth")]:
        for mode,action in [("head","Take the first"),("tail","Take the final"),
                            ("drop","Discard the first"),("clip","Discard the final")]:
            for left,right in [("values","limit"),("seq","n")]:
                yield [mode,step,left,right,
                       f"def pick({left}, {right}):\n    # {action} {right} elements. Keep every {ordinal} "
                       f"element of the result starting with the first.\n    # Use list slicing on {left}. "
                       f"0 <= {right} <= len({left}).\n    return"]


def divergence(ids,correct,generated):
    check(correct[:len(ids)]==ids,"repair alignment")
    for j,(a,b) in enumerate(zip(correct[len(ids):],generated)):
        if a!=b:
            return ["fit",a,*correct[:len(ids)+j]]
    raise ValueError("no differing decision")


def setup():
    check(os.environ["SLIE_THREADS"]=="4","threads")
    decisions = list(audit(SOURCE))
    spec = plan()
    prompts = [spec["prefix"]+t[-1] for t in spec["tasks"]]
    tests = list(held())
    check(len({t[-1] for t in tests+spec["tasks"]})==80,"overlap")
    repairs = [specification(t)[0].decode() for t in spec["tasks"]]
    ids = r.encode(prompts)
    labels = r.encode([p+a for p,a in zip(prompts,repairs,strict=True)])
    keep,train,filtered = [],{},[]
    for i,(row,decision) in enumerate(zip(r.read(SOURCE/"int4.json"),decisions,strict=True)):
        tokens = [x[0] for x in row["rows"]]
        if decision["grades"]["int4"]=="pass":
            end = next(j for j,x in enumerate(row["rows"]) if b"\n" in bytes.fromhex(x[1]))
            keep.append(["keep",len(ids[i]),*ids[i],*tokens[:end]])
        if decision["grades"]["int4"]=="wrong":
            train[i] = divergence(ids[i],labels[i],tokens)
            if decision["results"]["int4"]["status"]=="candidate":
                filtered.append(i)
    check((len(keep),len(train),len(filtered))==(4,41,22),"selection drift")
    arms = dict(filtered=filtered,all=list(train),random=sorted(random.Random(101).sample(list(train),22)))
    bodies,recipes = {},{}
    for name,group in arms.items():
        rows = keep+[train[i] for i in group]
        body = "".join(" ".join(map(str,row))+"\n" for row in rows).encode()
        bodies[name] = body
        recipes[name] = dict(indices=group,digest=hashlib.sha256(body).hexdigest(),
            counts=dict(span=len(group),keep=sum(len(x)-1-x[1] for x in keep)))
    paths = [__file__,TRAINER,fit.__file__,SOURCE/"plan.json",*(SOURCE/f"{f}.json" for f in spec["formats"])]
    return dict(inputs={str(p):r.t.digest(p) for p in paths},recipes=recipes,tests=tests,
                parent=PARENT.read_bytes()[-32:].hex(),model=r.t.digest(r.MODEL),
                criterion="gain on held tasks without losses for every format and beat both controls on net gains"),bodies


def run(out,train):
    spec,bodies = setup()
    if train:
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(spec))
    check(r.read(out/"plan.json")==spec,"fit plan")
    for name,body in bodies.items():
        path = out/f"{name}.slie"
        record = path.with_suffix(".json")
        if train:
            start = monotonic()
            raw = subprocess.check_output([TRAINER,r.MODEL,path,"--seed","101",*fit.h.r.FLAGS,
                                           "--parent",PARENT],input=body,timeout=900)
            info = dict(x.split("\t") for x in raw.decode().splitlines())
            record.write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
        data = r.read(record)
        fit.validate(path,101,body,spec["recipes"][name]["counts"],data["info"],spec["parent"],spec["model"],2)
        print(name,data,flush=True,file=sys.stderr)
    return spec


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(Path(sys.argv[2]),sys.argv[1]=="fit")
