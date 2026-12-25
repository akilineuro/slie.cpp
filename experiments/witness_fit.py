"""Learn from verified synthetic edits and retries while replaying opposite decisions."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import bounds_candidates as evidence
from bounds_live import SOURCE,PARENT,r,transfer,check,tasks
from boundary_fit import fit,prior
from audit_selective import decode

ROOT = Path("runs/witness-fit-01")
BANK = evidence.SOURCE
TRAINER = fit.base.TRAINER
FLAGS = fit.base.FLAGS


def held():
    for group in (("size","offset","amount","width"),("number","length","span","total")):
        for name in ("gather_subset","sample_window"):
            for right in group:
                for step in (2,4,5,7):
                    for mode,verb in (("head","Keep"),("drop","Remove")):
                        yield [mode,step,"stream",right,
                               f"def {name}(stream, {right}):\n    # {verb} the first {right} values of stream. "
                               f"From the resulting list take positions 0, {step}, {step*2}, ... using Python slicing.\n"
                               f"    # Assume 0 <= {right} <= len(stream).\n    return"]


def protect(prompt,generated,width):
    check(len(generated)>width and width in (1,2),"guard width")
    return ["keep-fp32",len(prompt)+1,*prompt,*generated[:width]]


def targets(prompt,label,generated,digit):
    check(label[:len(prompt)]==prompt and label[-2]==digit,"label")
    first = fit.base.divergence(prompt,label,generated)
    stride = ["fit",digit,*label[:-2]]
    return [first] if first==stride else [first,stride]


def setup():
    check(os.environ["SLIE_THREADS"]=="4","threads")
    chosen = json.loads(json.dumps(evidence.candidates()))
    check(chosen==r.read(BANK/"candidates.json"),"candidate drift")
    selected = [x["index"] for x in chosen if x["opposite_passed"]]
    check(len(selected)==23 and len(set(selected+[i^1 for i in selected]))==46,"pair coverage")
    old = r.read(SOURCE)
    panel = list(tasks())
    tests = list(held())
    live = r.read(BANK/"plan.json")
    check(live["tasks"]==panel and old["prefix"]==live["prefix"] and
          len({t[-1] for t in old["tasks"]+panel+tests})==864,"overlap")
    history = prior.SOURCE/"fp32-contrast.json"
    check(old["inputs"][str(history)]==r.t.digest(history),"historical drift")
    bank = r.read(history)
    guards,rows = [],[]
    def encode(texts):
        return [x for start in range(0,len(texts),32) for x in r.encode(texts[start:start+32])]
    texts = [old["prefix"]+t[-1] for t in panel]
    ids = encode(texts)
    check(list(map(len,ids))==live["lengths"],"alignment")
    historical = [old["tasks"][144+i] for i in old["protected"]]
    earlier = encode([old["prefix"]+t[-1] for t in historical])
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                 {x[0] for i in old["protected"] for x in bank[i]})
    for i,t,prompt in zip(old["protected"],historical,earlier,strict=True):
        line = transfer.line(bank[i],pieces,len(prompt))
        check(all(transfer.verify(*t[2:4],line,fn,limit=64).status=="pass"
                  for fn in transfer.specification(t)[1:]),"previous pass")
        guards.append(protect(prompt,[x[0] for x in bank[i]],1))
    live_rows = r.read(BANK/"fp32-1.json")["rows"]
    labels = encode([texts[i]+bytes.fromhex(live_rows[i]["line"]).decode("ascii") for i in selected])
    digits = dict(zip((2,4,5,7),r.encode(["2","4","5","7"]),strict=True))
    for i,label in zip(selected,labels,strict=True):
        opposite = live_rows[i^1]["ids"][0]
        guards.append(protect(ids[i^1],opposite,2))
        digit, = digits[panel[i][1]]
        rows.extend(targets(ids[i],label,live_rows[i]["ids"][0],digit))
    body = "".join(" ".join(map(str,row))+"\n" for row in guards+rows).encode()
    check(sum(len(x)-1-x[1] for x in guards)==60 and 23<=len(rows)<=46 and len(body)<=1<<20,"budget")
    files = [__file__,evidence.__file__,SOURCE,history,BANK/"plan.json",BANK/"candidates.json",
             r.MODEL,PARENT,TRAINER,transfer.__file__,os.environ["SLIE_LIBRARY"],
             *(BANK/f"{fmt}-1.json" for fmt in live["formats"])]
    return dict(inputs={str(p):r.t.digest(p) for p in files},tests=tests,selected=selected,
                recipe=sha256(body).hexdigest(),targets=len(rows),flags=FLAGS,
                criterion="gain complete pairs in both fresh counter groups with zero individual losses across all 864 tasks in each format"),body


def run(out,train):
    spec,body = setup()
    path = out/"witness.slie"
    if train:
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(spec))
        print("targets",spec["targets"],"bytes",len(body),flush=True)
        start = monotonic()
        output = subprocess.check_output([TRAINER,r.MODEL,path,"--seed","101",*FLAGS,
                                          "--parent",PARENT],input=body,timeout=900)
        info = dict(x.split("\t") for x in output.decode().splitlines())
        (out/"record.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    check(spec==r.read(out/"plan.json"),"plan drift")
    record = r.read(out/"record.json")
    info = record["info"]
    raw = path.read_bytes()
    header = (b"final-down-v1/log2/seed101\nno-loss-stop-v1\nshared-prefix-v1\n"
              b"batch-suffixes-v1\nmetal-tagged-replay-v1\n")
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==spec["inputs"][str(r.MODEL)] and
          raw[56:88]==sha256(header+body).digest() and raw[56:88].hex()==info["recipe_id"] and
          raw[88:120]==PARENT.read_bytes()[-32:] and raw[88:120].hex()==info["parent_id"] and
          raw[-32:]==sha256(raw[:-32]).digest() and raw[-32:].hex()==info["adapter_id"],"identity")
    check(info["rank"]=="12" and info["steps"]=="24" and int(info["targets"])==spec["targets"] and
          info["protected_rows"]=="120" and info["metal_fp32_rows"]=="60" and
          0<=float(info["max_drift"])<1e-4 and
          0<=float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    print(record,file=sys.stderr,flush=True)
    return spec


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(ROOT,sys.argv[1]=="fit")
