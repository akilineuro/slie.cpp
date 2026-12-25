"""Vary replay language while preserving each slot's operation and stride."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import tagged_fit as previous
import precision_transfer as transfer
from precision_bank import check, r, plan

CONTROL = Path("runs/tagged-fit-01")
DIAGNOSTICS = [Path(f"runs/{name}-transfer-01") for name in ("precision","tagged")]


def fresh():
    for style in range(2):
        for step,ordinal in [(3,"third"),(5,"fifth"),(7,"seventh"),(9,"ninth")]:
            for mode,action in [("head","Keep the first"),("tail","Keep the last"),
                                ("drop","Discard the first"),("clip","Discard the last")]:
                for left,right in [("entries","amount"),("numbers","total")]:
                    if style:
                        text = (f"    # {action} {right} elements of {left}. Return the elements at "
                                f"positions 0, {step}, {step*2}, ... in the resulting list.")
                    else:
                        text = (f"    # {action} {right} elements of {left}. From that list take every "
                                f"{ordinal} element starting with the first.")
                    yield [mode,step,left,right,f"def choose({left}, {right}):\n{text}\n"
                           f"    # Use list slicing. 0 <= {right} <= len({left}).\n    return"]


def replacements(tasks,selected,panels):
    slots = {tuple(tasks[i][:2]):slot for slot,(i,_) in enumerate(selected)}
    swaps = []
    for (mode,step),slot in slots.items():
        check(mode in ("head","tail"),"unexpected guard")
        bank = int(mode=="tail")
        left = "data" if bank else ("seq" if step==5 else "values")
        index, = [j for j,t in enumerate(panels[bank]) if j>=48 and t[:3]==[mode,step,left]]
        swaps.append([slot,bank,index])
    check(len(swaps)==7,"coverage")
    return sorted(swaps)


def setup():
    old,payloads = previous.setup()
    check(r.read(CONTROL/"plan.json")==old,"old selection")
    info = r.read(CONTROL/"uniform.json")["info"]
    previous.validate(CONTROL/"uniform.slie",payloads["uniform"],info,old)
    source = plan()
    panels = [r.read(d/"plan.json") for d in DIAGNOSTICS]
    banks = [r.read(d/"int4-parent.json") for d in DIAGNOSTICS]
    check(all(p["prefix"]==source["prefix"] and p["tasks"][:48]==source["tasks"] for p in panels),
          "diagnostic mismatch")
    check(panels[0]["tasks"][48:]==list(previous.prior.old.held()) and
          panels[1]["tasks"][48:]==old["tests"],"diagnostic tasks")
    swaps = replacements(source["tasks"],old["selected"],[p["tasks"] for p in panels])
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                                {x[0] for _,b,i in swaps for x in banks[b][i]})
    ids = r.encode([source["prefix"]+panels[b]["tasks"][i][-1] for _,b,i in swaps])
    rows = payloads["uniform"].splitlines(keepends=True)
    for (slot,b,i),tokens in zip(swaps,ids,strict=True):
        task = panels[b]["tasks"][i]
        seq = banks[b][i]
        answer = transfer.line(seq,pieces,len(tokens))
        check(len(seq)>=3 and all(transfer.verify(*task[2:4],answer,f,limit=64).status=="pass"
              for f in transfer.specification(task)[1:]),"unverified guard")
        check(rows[slot].startswith(b"keep-int4 "),"unexpected row")
        rows[slot] = " ".join(map(str,["keep-int4",len(tokens)+1,*tokens,seq[0][0],seq[1][0]])).encode()+b"\n"
    body = b"".join(rows)
    tests = list(fresh())
    seen = source["tasks"]+panels[0]["tasks"][48:]+panels[1]["tasks"][48:]
    check(len({t[-1] for t in seen+tests})==176 and
          not {n for t in seen for n in t[2:4]}&{n for t in tests for n in t[2:4]},"test overlap")
    paths = [__file__,previous.__file__,previous.TRAINER,CONTROL/"plan.json",CONTROL/"uniform.slie",
             *(d/f for d in DIAGNOSTICS for f in ("plan.json","int4-parent.json"))]
    return dict(inputs={str(p):r.t.digest(p) for p in paths},model=old["model"],parent=old["parent"],
                tests=tests,swaps=swaps,digest=hashlib.sha256(body).hexdigest(),
                criterion="no losses on source, diagnostic or fresh prompts and fresh gains in every format"),body


def run(out,train):
    spec,body = setup()
    path = out/"varied.slie"
    record = out/"varied.json"
    if train:
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(spec))
        start = monotonic()
        raw = subprocess.check_output([previous.TRAINER,r.MODEL,path,"--seed","101",
              *previous.prior.old.fit.h.r.FLAGS,"--metal-replay","--parent",previous.prior.old.PARENT],
              input=body,timeout=900)
        info = dict(x.split("\t") for x in raw.decode().splitlines())
        record.write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    check(r.read(out/"plan.json")==spec,"input drift")
    data = r.read(record)
    previous.validate(path,body,data["info"],spec)
    print(data,file=sys.stderr,flush=True)
    return spec


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(Path(sys.argv[2]),sys.argv[1]=="fit")
