"""Trade 30 ordinal replay positions for six correct skip-first completions."""
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys
from time import monotonic

import closing_fit as previous
import numeric_fit as base
from numeric_fit import check,r,transfer

SOURCE = Path("runs/closing-transfer-01")


def held():
    for left,right in [("elements","span"),("buffer","width")]:
        for step in range(2,10):
            for mode,action in [("head","Take the first"),("tail","Take the last"),
                                ("drop","Skip the first"),("clip","Skip the last")]:
                if left=="elements":
                    text = (f"{action} {right} entries of {left}. Use list slicing to select "
                            f"indices 0, {step}, {2*step}, ... from that result.")
                else:
                    text = (f"{action} {right} items from {left}. From the resulting sequence "
                            f"return offsets 0, {step}, {2*step}, {3*step}, ... using a slice.")
                yield [mode,step,left,right,f"def reduce_list({left}, {right}):\n    # {text}\n"
                       f"    # Assume 0 <= {right} <= len({left}).\n    return"]


def swap(body,guards):
    rows = body.splitlines(keepends=True)
    check(len(rows)==72 and all(x.startswith(b"keep-fp32 ") for x in rows[:8])
          and all(x.startswith(b"fit ") for x in rows[8:]),"control structure")
    replay = [rows[i] for i in (0,2,4,6)] + guards
    counts = [len(row.split())-1-int(row.split()[1]) for row in replay]
    check(counts==[6,8,8,8]+[5]*6 and all(row.startswith(b"keep-fp32 ") and
          row.endswith(b"\n") for row in replay),"replay budget")
    result = b"".join(replay+rows[8:])
    check(len(result)<=1<<20,"payload")
    return result


def setup():
    control,bodies = base.setup()
    check(control==r.read(previous.CONTROL/"plan.json"),"control drift")
    base.validate(previous.CONTROL/"digit.slie",r.read(previous.CONTROL/"digit.json")["info"],
                  bodies["digit"],control,"digit")
    old = r.read(SOURCE/"plan.json")
    tasks = list(previous.fresh())
    tests = list(held())
    check(tasks==old["tasks"][240:] and len({t[-1] for t in old["tasks"]+tests})==336 and
          not {s for t in tests for s in t[2:4]} & {s for t in old["tasks"] for s in t[2:4]},"overlap")
    check(old["inputs"][str(base.PARENT)]==r.t.digest(base.PARENT),"parent")
    bank = r.read(SOURCE/"fp32-parent.json")[-32:]
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for row in bank for x in row})
    prompts = r.encode([old["prefix"]+t[-1] for t in tasks])
    guards,selected = [],[]
    for i,(task,tokens,row) in enumerate(zip(tasks,prompts,bank,strict=True)):
        if task[0]!="drop":
            continue
        line = transfer.line(row,pieces,len(tokens))
        a,b = [transfer.verify(*task[2:4],line,fn,limit=64) for fn in transfer.specification(task)[1:]]
        check(a==b,"disagreement")
        if a.status=="pass":
            selected.append(i)
            fields = ["keep-fp32",len(tokens),*tokens,*[x[0] for x in row[:-1]]]
            guards.append((" ".join(map(str,fields))+"\n").encode())
    body = swap(bodies["digit"],guards)
    files = [__file__,base.__file__,previous.__file__,previous.CONTROL/"plan.json",
             SOURCE/"plan.json",SOURCE/"fp32-parent.json"]
    return dict(inputs={str(p):r.t.digest(p) for p in files},selected=selected,tests=tests,
                recipe=sha256(body).hexdigest(),criterion="new head gains and no lost passes on any panel per format"),control,body


def run(out,train):
    spec,control,body = setup()
    path = out/"guarded.slie"
    if train:
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(spec))
        start = monotonic()
        raw = subprocess.check_output([base.TRAINER,r.MODEL,path,"--seed","101",*base.FLAGS,
                                       "--parent",base.PARENT],input=body,timeout=900)
        info = dict(x.split("\t") for x in raw.decode().splitlines())
        (out/"guarded.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    check(spec==r.read(out/"plan.json"),"plan drift")
    record = r.read(out/"guarded.json")
    base.validate(path,record["info"],body,control,"digit")
    print(record,file=sys.stderr,flush=True)
    return spec


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(Path(sys.argv[2]),sys.argv[1]=="fit")
