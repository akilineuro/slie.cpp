"""Extend Contrast with eight verified remove-first repairs and matched keep controls."""
from hashlib import sha256
from pathlib import Path
from time import monotonic
import json
import subprocess
import sys

from wording_factorial import SOURCE,ROOT,prior,fit,r,transfer,check
from audit_selective import decode

PARENT = ROOT/"contrast.slie"
TRAIN = tuple(i for i in range(32) if i%4<2)
JOINED = ("size","length","number","offset")
SPLIT = ("span","amount","total","width")


def probes():
    for name in (*JOINED,*SPLIT,"num","count"):
        for fn in ("probe_items","slice_group"):
            for step in (3,9):
                for mode,verb in (("head","Keep"),("drop","Remove")):
                    yield [mode,step,"stream",name,
                           f"def {fn}(stream, {name}):\n    # {verb} the first {name} values of stream. "
                           f"From the resulting list take positions 0, {step}, {2*step}, ... using Python slicing.\n"
                           f"    # Assume 0 <= {name} <= len(stream).\n    return"]


def decisions(task,prompt,label,pieces):
    mode,step,left,right,_ = task
    opening,separator = {"head":(b"[:",b":"),"drop":(b"[",b"::")}[mode]
    expected = [b" "+left.encode(),opening,right.encode(),separator,str(step).encode(),b"]\n"]
    check(label[:len(prompt)]==prompt and [pieces[t] for t in label[len(prompt):]]==
          [(False,b) for b in expected],"unexpected target boundary")
    return [["fit",label[i],*label[:i]] for i in range(len(prompt)+1,len(label)-1)]


def setup():
    previous,control,body = fit.setup()
    check(previous==r.read(ROOT/"plan.json"),"previous plan")
    fit.base.validate(PARENT,r.read(ROOT/"contrast.json")["info"],body,control,"digit")
    spec = r.read(SOURCE/"plan.json")
    tasks = [spec["tasks"][i] for i in TRAIN]
    tests = list(probes())
    old = r.read(prior.SOURCE/"plan.json")
    check(len({t[-1] for t in old["tasks"]+spec["tasks"]+tests})==672,"overlap")
    prompts = [spec["prefix"]+t[-1] for t in tasks]
    rules = [transfer.specification(t) for t in tasks]
    ids = r.encode(prompts)
    labels = r.encode([p+rule[0].decode() for p,rule in zip(prompts,rules,strict=True)])
    banks = {fmt:r.read(SOURCE/f"{fmt}-0.json")["rows"] for fmt in ("fp32","int8")}
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
          {x for p,l in zip(ids,labels) for x in l[len(p):]} |
          {x for bank in banks.values() for i in TRAIN if i%2 for x in bank[i]["ids"][1]})
    rows,witnesses = [],[]
    for i,task,prompt,label,rule in zip(TRAIN,tasks,ids,labels,rules,strict=True):
        if i%2:
            check(task[0]=="drop","role")
            lines = {fmt:decode(bank[i]["ids"][1],pieces) for fmt,bank in banks.items()}
            decision = fit.slice_precision.screen(*task[2:4],lines["int8"],*rule,lambda:lines["fp32"])
            check(decision.status=="candidate","unconfirmed error")
            witnesses.append([i,*decision.witness[:2]])
        rows.extend(decisions(task,prompt,label,pieces))
    payload = b"".join(body.splitlines(keepends=True)[:14])+"".join(
          " ".join(map(str,row))+"\n" for row in rows).encode()
    check(len(witnesses)==8 and len(rows)==64 and len(payload)<=1<<20,"budget")
    files = [__file__,fit.__file__,PARENT,ROOT/"plan.json",SOURCE/"plan.json",r.MODEL,fit.base.TRAINER,
             *(SOURCE/f"{fmt}-0.json" for fmt in banks)]
    return dict(inputs={str(p):r.t.digest(p) for p in files},tests=tests,witnesses=witnesses,
                recipe=sha256(payload).hexdigest(),train=list(TRAIN),
                criterion="new complete pairs in both unseen token groups with no individual losses on any panel per format"),payload


def run(out,train):
    spec,payload = setup()
    path = out/"boundary.slie"
    if train:
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(spec))
        start = monotonic()
        raw = subprocess.check_output([fit.base.TRAINER,r.MODEL,path,"--seed","101",*fit.base.FLAGS,
                                       "--parent",PARENT],input=payload,timeout=900)
        info = dict(x.split("\t") for x in raw.decode().splitlines())
        (out/"boundary.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    from wording_archive import matches
    check(matches(spec,r.read(out/"plan.json"),__file__),"plan drift")
    record = r.read(out/"boundary.json")
    info = record["info"]
    raw = path.read_bytes()
    header = (b"final-down-v1/log2/seed101\nno-loss-stop-v1\nshared-prefix-v1\n"
              b"batch-suffixes-v1\nmetal-tagged-replay-v1\n")
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==spec["inputs"][str(r.MODEL)] and
          raw[56:88]==sha256(header+payload).digest() and raw[56:88].hex()==info["recipe_id"] and
          raw[88:120]==PARENT.read_bytes()[-32:] and raw[88:120].hex()==info["parent_id"] and
          raw[-32:]==sha256(raw[:-32]).digest() and raw[-32:].hex()==info["adapter_id"],"identity")
    check(info["rank"]=="12" and info["steps"]=="24" and info["targets"]=="64" and
          info["protected_rows"]=="120" and info["metal_fp32_rows"]=="60" and
          0<=float(info["max_drift"])<1e-4 and
          0<=float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    print(record,file=sys.stderr,flush=True)
    return spec


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(Path(sys.argv[2]),sys.argv[1]=="fit")
