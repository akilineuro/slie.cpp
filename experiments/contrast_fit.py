"""Pair independently verified take-first repairs with skip-first contrasts."""
from hashlib import sha256
from pathlib import Path
from time import monotonic
import json
import subprocess
import sys

import decision_fit as previous
from decision_fit import base,r,check
from numeric_fit import transfer,slice_precision

OLD = Path("runs/decision-transfer-01")
COMPACT = Path("runs/decision-fit-01")
NAMES = ("pick_every","read_stride","filter_series","gather")


def held():
    for j,name in enumerate(NAMES):
        for mode,step,left,right,text in list(previous.reserved())[:16]:
            text = text.replace("sample_every",name)
            if j>=2:
                left,right = "series","count"
                text = text.replace("samples",left).replace("num",right)
            yield [mode,step,left,right,text]


def targets(prompt,labels,mode,step,pieces):
    check(mode in ("head","drop") and labels[:len(prompt)]==prompt,"alignment")
    tail = labels[len(prompt):]
    parts = [b" samples",b"[:",b"num",b":"] if mode=="head" else [b" samples",b"[num",b"::"]
    check([pieces[t] for t in tail]==[(False,x) for x in parts+[str(step).encode(),b"]\n"]],"token boundaries")
    return [["fit",tail[i],*prompt,*tail[:i]] for i in ((1,3,4) if mode=="head" else (1,))]


def setup():
    recipe,control,guarded = previous.prior.setup()
    check(recipe==r.read(previous.ROOT/"plan.json"),"previous fit drift")
    matched,bodies = base.setup()
    check(matched==control,"control drift")
    compact = previous.compact(bodies["digit"],guarded)
    check(sha256(compact).hexdigest()==r.read(COMPACT/"plan.json")["recipe"],"recipe drift")
    base.validate(COMPACT/"compact.slie",r.read(COMPACT/"compact.json")["info"],compact,control,"digit")
    old = r.read(OLD/"plan.json")
    tasks = list(previous.reserved())
    tests = list(held())
    check(old["tasks"][368:]==tasks and len({t[-1] for t in old["tasks"]+tests})==464,"overlap")
    prompts = [old["prefix"]+t[-1] for t in tasks]
    ids = r.encode(prompts)
    rules = [transfer.specification(t) for t in tasks]
    labels = r.encode([p+rule[0].decode() for p,rule in zip(prompts,rules,strict=True)])
    banks = {fmt:r.read(OLD/f"{fmt}-parent.json")[32:] for fmt in ("fp32","int8")}
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
        {t for p,l in zip(ids,labels) for t in l[len(p):]} |
        {x[0] for bank in banks.values() for row in bank for x in row})
    rows,witnesses = [],[]
    for i,(task,prompt,label,rule) in enumerate(zip(tasks,ids,labels,rules,strict=True)):
        mode,step,left,right,text = task
        if mode=="head":
            check(tasks[i+8]==["drop",step,left,right,text.replace("Retain","Skip")],"contrast")
            lines = {fmt:transfer.line(bank[i],pieces,len(prompt)) for fmt,bank in banks.items()}
            decision = slice_precision.screen(left,right,lines["int8"],*rule,lambda:lines["fp32"])
            check(decision.status=="candidate","unconfirmed head error")
            witnesses.append([i,*decision.witness[:2]])
        rows.extend(targets(prompt,label,mode,step,pieces))
    check(len(rows)==64 and len(witnesses)==16,"coverage")
    body = b"".join(compact.splitlines(keepends=True)[:14])+"".join(
        " ".join(map(str,row))+"\n" for row in rows).encode()
    check(len(body)<=1<<20,"payload")
    files = [__file__,previous.__file__,COMPACT/"plan.json",OLD/"plan.json",base.TRAINER,
             r.MODEL,base.PARENT,transfer.__file__,slice_precision.__file__,
             *(OLD/f"{fmt}-parent.json" for fmt in banks)]
    return dict(inputs={str(p):r.t.digest(p) for p in files},tests=tests,witnesses=witnesses,
                recipe=sha256(body).hexdigest(),
                criterion="one or more new complete pairs per held name and no lost individual passes at each precision"),control,body


def run(out,train):
    spec,control,body = setup()
    path = out/"contrast.slie"
    if train:
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(spec))
        start = monotonic()
        raw = subprocess.check_output([base.TRAINER,r.MODEL,path,"--seed","101",*base.FLAGS,
                                       "--parent",base.PARENT],input=body,timeout=900)
        info = dict(x.split("\t") for x in raw.decode().splitlines())
        (out/"contrast.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    check(spec==r.read(out/"plan.json"),"plan drift")
    record = r.read(out/"contrast.json")
    base.validate(path,record["info"],body,control,"digit")
    print(record,file=sys.stderr,flush=True)
    return spec


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(Path(sys.argv[2]),sys.argv[1]=="fit")
