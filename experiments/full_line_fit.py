"""Replay every decision on successful opposite responses at the measured cache precision."""
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import monotonic

import witness_fit as control
from opening_transfer import ORIGINAL,check,transfer,r,PARENT,ROOT

OLD = Path("runs/opening-transfer-01")
OUT = Path("runs/full-line-fit-01")
TOOL = Path("build-full-replay/slie-fit-down")
FLAGS = [*control.FLAGS,"--extended-replay"]


def fresh():
    for changed in (False,True):
        for t in list(control.held())[:32]+list(control.held())[64:96]:
            text = t[-1].replace("gather_subset","choose_sequence")
            if changed:
                text = text.replace("Keep the","Retain the").replace("Remove the","Skip the")
            yield [*t[:4],text]


def protect(fmt,ids,tokens):
    check(fmt in ("fp32","int8","int4") and len(ids)>2048 and 1<=len(tokens)<=32,"guard")
    return [f"keep-{fmt}",len(ids),*ids,*tokens[:-1]]


def encode(texts):
    return [x for i in range(0,len(texts),32) for x in r.encode(texts[i:i+32])]


def setup():
    old,base = control.setup()
    check(old==r.read(ROOT/"plan.json"),"source drift")
    spec = r.read(OLD/"plan.json")
    tests = list(fresh())
    check(len({t[-1] for t in spec["tasks"]+tests})==1056,"overlap")
    indices = spec["protected"]+[128+(i^1) for i in old["selected"]]
    check(len(set(indices))==37 and spec["selected"]==old["selected"],"groups")
    prompts = encode([spec["prefix"]+spec["tasks"][i][-1] for i in indices])
    rules = [transfer.specification(spec["tasks"][i])[1:] for i in indices]
    guards,counts,groups = [],{},{}
    files = [__file__,TOOL,ROOT/"plan.json",OLD/"plan.json",PARENT,r.MODEL,os.environ["SLIE_LIBRARY"]]
    for fmt in spec["formats"]:
        paths = [ORIGINAL/"contrast"/f"{fmt}-{group}.json" for group in ("transfer","history")]
        files.extend(paths)
        bank = r.read(paths[0])+r.read(paths[1])
        check(len(bank)==864,"bank")
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for i in indices for x in bank[i]})
        counts[fmt],groups[fmt] = 0,[]
        for i,prompt,pair in zip(indices,prompts,rules,strict=True):
            if i in spec["protected"] and fmt!="fp32":
                continue
            check(len(prompt)==spec["lengths"][i],"prompt")
            line = transfer.line(bank[i],pieces,len(prompt))
            a,b = [transfer.verify(*spec["tasks"][i][2:4],line,fn,limit=64) for fn in pair]
            check(a==b,"oracles")
            if a.status!="pass":
                continue
            tokens = [x[0] for x in bank[i]]
            guards.append(protect(fmt,prompt,tokens))
            counts[fmt] += len(tokens)
            groups[fmt].append(i)
    check(counts==dict(fp32=224,int8=134,int4=101) and len(guards)==77,"protection")
    targets = base.splitlines(keepends=True)[37:]
    body = "".join(" ".join(map(str,row))+"\n" for row in guards).encode()+b"".join(targets)
    check(len(targets)==46 and all(x.startswith(b"fit ") for x in targets) and len(body)<=2<<20,"budget")
    return dict(inputs={str(p):r.t.digest(p) for p in files},tests=tests,groups=groups,counts=counts,
                flags=FLAGS,recipe=sha256(body).hexdigest(),
                criterion="gain complete pairs in both new wording groups and lose zero parent successes across 1056 prompts per precision"),body


def validate(plan):
    check(all(r.t.digest(k)==v for k,v in plan["inputs"].items()),"frozen inputs")
    record = r.read(OUT/"record.json")
    info = record["info"]
    raw = (OUT/"full.slie").read_bytes()
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==plan["inputs"][str(r.MODEL)] and
          raw[56:88].hex()==info["recipe_id"] and raw[88:120]==PARENT.read_bytes()[-32:] and
          raw[88:120].hex()==info["parent_id"] and raw[-32:]==sha256(raw[:-32]).digest()
          and raw[-32:].hex()==info["adapter_id"],"identity")
    check(info["rank"]=="12" and int(info["steps"]) in range(1,25) and info["targets"]=="46" and
          info["protected_rows"]=="918" and all(int(info[f"metal_{fmt}_rows"])==n for fmt,n in plan["counts"].items())
          and 0<=float(info["max_drift"])<1e-4 and
          0<=float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return record


def run(train):
    spec,body = setup()
    if train:
        OUT.mkdir(mode=0o700,exist_ok=False)
        (OUT/"plan.json").write_text(json.dumps(spec))
        print(spec["counts"],len(body),flush=True)
        start = monotonic()
        output = subprocess.check_output([TOOL,r.MODEL,OUT/"full.slie","--seed","101",*FLAGS,
                                         "--parent",PARENT],input=body,timeout=1200)
        info = dict(x.split("\t") for x in output.decode().splitlines())
        (OUT/"record.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    check(spec==r.read(OUT/"plan.json"),"plan")
    record = validate(spec)
    header = (b"final-down-v1/log2/seed101\nno-loss-stop-v1\nshared-prefix-v1\n"
              b"batch-suffixes-v1\nmetal-tagged-replay-v1\nextended-replay-v1\n")
    check(sha256(header+body).hexdigest()==record["info"]["recipe_id"],"recipe")
    print(record,flush=True)
    return spec


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(sys.argv[1]=="fit")
