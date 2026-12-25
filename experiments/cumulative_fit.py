"""Train a child of Full on verified failures while preserving its measured gains."""
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys
from time import monotonic

import audit_regression_guard as prior
from regression_guard_fit import FLAGS,TOOL,encode,r,check,transfer

OUT = Path("runs/cumulative-fit-01")
PARENT = prior.PATHS["full"]
CHILD = OUT/"child.slie"
REPORT = prior.fit.OUT/"report.jsonl"
HEADER = (b"final-down-v1/log2/seed101\nno-loss-stop-v1\nshared-prefix-v1\n"
          b"batch-suffixes-v1\nmetal-tagged-replay-v1\nextended-replay-v1\n")


def fresh():
    for t in prior.fit.fresh():
        yield [*t[:4],t[-1].replace("extract_samples","sample_series").replace(
            "In the result select indices","From what remains use offsets")]


def select(a,b,extra):
    check(len(a)==len(b) and all(s in ("wrong","unsupported","pass") for s in a+b),"grades")
    check(len(set(extra))==len(extra) and all(0<=i<len(b) and b[i]=="unsupported" for i in extra),"supplement")
    gain = [i for i,(x,y) in enumerate(zip(a,b)) if y=="pass" and x!="pass"]
    loss = [i for i,(x,y) in enumerate(zip(a,b)) if x=="pass" and y!="pass" and i not in extra]
    return gain,loss


def window(fmt,prompt,tokens,pos,train):
    check(fmt in ("fp32","int8","int4") and prompt and 1<=pos<=len(tokens),"decision")
    n = min(3 if train else 2,len(tokens)-pos+1)
    start = len(prompt)+pos-1
    return ["span" if train else "keep-"+fmt,start,*prompt,*tokens[:pos-1+n-int(not train)]],n


def setup():
    spec = prior.panel()
    prior.previous.fit.validate(r.read(prior.BASE/"plan.json"))
    stored = list(map(json.loads,REPORT.read_text().splitlines()))
    checked = list(prior.audit(spec,spec["formats"]))
    check(json.loads(json.dumps(checked))==stored,"prior report")
    tests = list(fresh())
    check(len(tests)==128 and len({t[-1] for t in tests+spec["tasks"]})==1312,"overlap")
    protected,training,groups,counts = [],[],{},{}
    targets = 0
    for d in stored:
        fmt = d["format"]
        gains,losses = select(d["grades"]["contrast"],d["grades"]["full"],d["extra"]["full"])
        special = d["extra"]["full"]
        a,b = [prior.load(fmt,k) for k in ("contrast","full")]
        ids = gains+special+losses
        prompts = encode([spec["prefix"]+spec["tasks"][i][-1] for i in ids])
        groups[fmt] = dict(gains=gains,repairs=losses,supplement=special)
        counts[fmt] = 0
        for i,prompt in zip(ids,prompts,strict=True):
            check(len(prompt)==spec["lengths"][i],"prompt")
            pos = prior.first_change(a[i],b[i])
            train = i in losses
            tokens = [x[0] for x in (a if train else b)[i]]
            row,n = window(fmt,prompt,tokens,pos,train)
            if train:
                training.append(row)
                targets += n
            else:
                protected.append(row)
                counts[fmt] += n
    body = "".join(" ".join(map(str,row))+"\n" for row in protected+training).encode()
    check(len(protected)==175 and len(training)==17 and targets<=64 and
          sum(counts.values())<=512 and len(body)<=2<<20,"budget")
    paths = [__file__,prior.__file__,REPORT,prior.fit.OUT/"plan.json",TOOL,PARENT,r.MODEL]
    return dict(inputs={str(p):r.t.digest(p) for p in paths},groups=groups,tests=tests,counts=counts,
                targets=targets,flags=FLAGS,recipe=sha256(HEADER+body).hexdigest(),size=len(body),
                criterion="retain every Full primary and supplemental success, restore every repair, gain complete pairs over Full in each fresh group at each precision"),body


def validate(plan):
    check(all(r.t.digest(k)==v for k,v in plan["inputs"].items()),"input drift")
    job = r.read(OUT/"record.json")
    d = job["info"]
    raw = CHILD.read_bytes()
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and raw[56:88].hex()==d["recipe_id"]==plan["recipe"] and
          raw[88:120]==PARENT.read_bytes()[-32:] and raw[88:120].hex()==d["parent_id"]
          and sha256(raw[:-32]).digest()==raw[-32:] and raw[-32:].hex()==d["adapter_id"],"lineage")
    check(d["rank"]=="16" and int(d["targets"])==plan["targets"] and
          int(d["protected_rows"])==2*sum(plan["counts"].values()) and
          all(int(d[f"metal_{k}_rows"])==v for k,v in plan["counts"].items()) and
          0<=float(d["max_drift"])<1e-4 and 1<=int(d["steps"])<=24 and
          0<=float(d["training_nll"])<float(d["initial_nll"])<float("inf"),"training")
    return job


def run(train):
    plan,body = setup()
    if train:
        OUT.mkdir(mode=0o700,exist_ok=False)
        (OUT/"plan.json").write_text(json.dumps(plan))
        print(plan["counts"],plan["targets"],len(body),flush=True)
        start = monotonic()
        output = subprocess.check_output([TOOL,r.MODEL,CHILD,"--seed","101",*FLAGS,"--parent",PARENT],
                                         input=body,timeout=1200)
        info = dict(x.split("\t") for x in output.decode().splitlines())
        (OUT/"record.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    check(plan==r.read(OUT/"plan.json"),"plan")
    print(validate(plan),flush=True)


if __name__=="__main__":
    check(sys.argv[1:] in (["fit"],["audit"]),"mode")
    run(sys.argv[1]=="fit")
