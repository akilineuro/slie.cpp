"""Repeat the complete-line experiment with exactly one additional guard per regression."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import full_line_transfer as previous
import full_line_changes as changes
from full_line_fit import check,r,transfer,TOOL,FLAGS,PARENT,encode

BASE = previous.OUT
OUT = Path("runs/regression-guard-fit-01")
CHILD = OUT/"guard.slie"


def fresh():
    for paraphrase in (False,True):
        for task in list(previous.fit.fresh())[:64]:
            mode,step,left,right,text = task
            text = text.replace("choose_sequence","extract_samples")
            if paraphrase:
                action = "Keep only" if mode=="head" else "Discard"
                text = text.replace("Keep the" if mode=="head" else "Remove the",action+" the")
                text = text.replace("From the resulting list take positions","In the result select indices")
            yield [mode,step,left,right,text]


def decision(fmt,prompt,original,changed,pos):
    check(fmt in ("fp32","int8","int4") and type(pos) is int and
          1<=pos<=min(len(original),len(changed)) and original[:pos-1]==changed[:pos-1]
          and original[pos-1]!=changed[pos-1],"first divergence")
    history = prompt+original[:pos-1]
    return [f"keep-{fmt}",len(history),*history]


def setup():
    plan,body = previous.fit.setup()
    check(plan==r.read(BASE/"plan.json"),"prior controls")
    previous.fit.validate(plan)
    source = previous.setup()
    check(r.read(previous.TARGET/"full"/"plan.json")==dict(source,adapter=r.t.digest(BASE/"full.slie")),"prior panel")
    report = changes.review()
    check(json.loads(json.dumps(report))==r.read(BASE/"changes.json"),"change drift")
    tests = list(fresh())
    check(len({t[-1] for t in tests+source["tasks"]})==1184,"overlap")
    files = [__file__,BASE/"changes.json",BASE/"report.jsonl",BASE/"plan.json",BASE/"full.slie",
             previous.TARGET/"full"/"plan.json",TOOL,PARENT,r.MODEL,changes.__file__]
    extra,guards,counts = [],{},dict(plan["counts"])
    for fmt in source["formats"]:
        losses = report[fmt]["losses"]
        guards[fmt] = []
        parents = previous.prior(fmt)+[previous.TARGET/"contrast"/f"{fmt}-fresh.json"]
        children = [previous.TARGET/"full"/f"{fmt}-{k}.json" for k in ("transfer","history","confirmation","fresh")]
        files.extend(parents+children)
        a,b = [sum([r.read(p) for p in paths],[]) for paths in (parents,children)]
        prompts = encode([source["prefix"]+source["tasks"][i][-1] for i,*_ in losses])
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for i,*_ in losses for bank in (a,b) for x in bank[i]})
        for (i,pos,_,_),prompt in zip(losses,prompts,strict=True):
            task = source["tasks"][i]
            check(i not in plan["groups"][fmt] and len(prompt)==source["lengths"][i],"overlap or length")
            rules = transfer.specification(task)[1:]
            for bank,passing in ((a,True),(b,False)):
                line = transfer.line(bank[i],pieces,len(prompt))
                x,y = [transfer.verify(*task[2:4],line,fn,limit=64) for fn in rules]
                check(x==y and (x.status=="pass")==passing,"regression")
            ids = [[x[0] for x in bank[i]] for bank in (a,b)]
            extra.append(decision(fmt,prompt,*ids,pos))
            guards[fmt].append([i,pos])
            counts[fmt] += 1
    check(counts==dict(fp32=225,int8=135,int4=111),"loss count")
    old = body.splitlines(keepends=True)
    check(len(old)==123 and all(x.startswith(b"fit ") for x in old[77:]),"targets")
    payload = b"".join(old[:77])+"".join(" ".join(map(str,row))+"\n" for row in extra).encode()+b"".join(old[77:])
    check(len(payload)<=2<<20 and len(extra)==12,"budget")
    return dict(inputs={str(p):r.t.digest(p) for p in files},guards=guards,counts=counts,tests=tests,
                recipe=sha256(payload).hexdigest(),flags=FLAGS,
                criterion="new complete pairs in each fresh wording group, retain every parent success and all earlier gains at every precision"),payload


def validate(plan):
    check(all(r.t.digest(p)==v for p,v in plan["inputs"].items()),"inputs")
    job = r.read(OUT/"record.json")
    info = job["info"]
    data = CHILD.read_bytes()
    check(data[:8]==b"SLIEFFN1" and data[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and data[56:88].hex()==info["recipe_id"] and data[88:120]==PARENT.read_bytes()[-32:]
          and data[88:120].hex()==info["parent_id"] and data[-32:]==sha256(data[:-32]).digest()
          and data[-32:].hex()==info["adapter_id"],"lineage")
    check(info["protected_rows"]=="942" and info["targets"]=="46" and info["rank"]=="12"
          and all(int(info[f"metal_{k}_rows"])==n for k,n in plan["counts"].items())
          and 1<=int(info["steps"])<=24 and 0<=float(info["max_drift"])<1e-4 and
          0<=float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"training")
    return job


def run(train):
    spec,body = setup()
    if train:
        OUT.mkdir(mode=0o700,exist_ok=False)
        (OUT/"plan.json").write_text(json.dumps(spec))
        print(spec["guards"],len(body),flush=True,file=sys.stderr)
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,CHILD,"--seed","101",*FLAGS,"--parent",PARENT],
                                      input=body,timeout=1200)
        info = dict(row.split("\t") for row in raw.decode().splitlines())
        (OUT/"record.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    check(spec==r.read(OUT/"plan.json"),"plan drift")
    job = validate(spec)
    header = (b"final-down-v1/log2/seed101\nno-loss-stop-v1\nshared-prefix-v1\n"
              b"batch-suffixes-v1\nmetal-tagged-replay-v1\nextended-replay-v1\n")
    check(job["info"]["recipe_id"]==sha256(header+body).hexdigest(),"recipe")
    print(job,file=sys.stderr,flush=True)
    return spec


if __name__=="__main__":
    check(sys.argv[1] in ("fit","audit"),"mode")
    run(sys.argv[1]=="fit")
