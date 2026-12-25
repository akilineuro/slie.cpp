"""Matched replay excluding terminal alternatives with identical first lines."""
from dataclasses import asdict
from hashlib import sha256
import csv
import json
import subprocess
import sys
from time import monotonic
import history_fit as baseline
from history_fit import SOURCE, TOOL, r, fit, check, save, protect, plan_replay
from history_margins import panels
from first_scale_collect import settings, artifact
from stride_batch_grade import transfer
from slie_cpp.line_replay import line_margins

ROOT = SOURCE/"line"
CHILD = ROOT/"child.slie"


def effective(prompts,bank,gaps,weights):
    matches = {i:[] for i in gaps}
    tokens = set()
    inputs = {}
    for j,chunk in enumerate(panels(prompts,bank,gaps)):
        path = SOURCE/f"{j}.tsv"
        inputs[str(path)] = r.t.digest(path)
        with path.open() as f:
            rows = [v for v in csv.DictReader(f,delimiter="\t") if v["adapter"]!="base"]
        digest = baseline.prior.identity(weights)
        for index,((i,ids),rec) in enumerate(zip(chunk,rows,strict=True)):
            a,b = int(rec["target"]),int(rec["rival"])
            check(rec["adapter"]==digest and int(rec["row"])==index and
                  a==ids[-2] and a!=b and rec["rank"]=="1" and
                  float(rec["margin"])==gaps[i][len(matches[i])],"score alignment")
            matches[i].append((a,b))
            tokens.update((a,b))
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,tokens)
    def raw(t):
        stop,v = pieces[t]
        return b"" if stop else v
    decisions = {i:[(raw(a),raw(b)) for a,b in pairs] for i,pairs in matches.items()}
    return line_margins(gaps,decisions),inputs


def build():
    prior,body,rows,parent = baseline.build()
    spec,n,_ = settings()
    check(parent==artifact(n),"parent")
    prompts = fit.encode([spec["prefix"]+t[-1] for t in spec["tasks"][144:]])
    bank = r.read(baseline.prior.SOURCE/"cold.json")["bank"][144:]
    gaps = {int(i):v for i,v in r.read(SOURCE/"gaps.json").items()}
    filtered,inputs = effective(prompts,bank,gaps,parent)
    existing = tuple(map(tuple,r.read(baseline.prior.ROOT/"plan.json")["positions"]))
    marks = r.read(SOURCE/"plan.json")["marks"]
    selection = plan_replay([dict(enumerate(marks[k])) for k in ("start","middle")],
                            filtered,existing,capacity=512-223)
    before = tuple(map(tuple,prior["positions"]["added"]))
    check(len(selection.added)==len(before) and selection.added!=before,"budget match")
    old = protect(prompts,bank,before)
    replacement = protect(prompts,bank,selection.added)
    check(body.count(old)==1,"prior guard window")
    updated = body.replace(old,replacement)
    check(len(updated)<=2<<20 and updated.split(b"span-at ",1)[1]==body.split(b"span-at ",1)[1],"targets")
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    files = [__file__,baseline.__file__,"python/slie_cpp/line_replay.py"]
    plan = dict(inputs={**prior["inputs"],**inputs,**{str(p):r.t.digest(p) for p in files}},
                parent=prior["parent"],recipe=sha256(header+updated).hexdigest(),size=len(updated),
                positions=asdict(selection),excluded=[i for i,v in gaps.items() if len(filtered[i])<len(v)],
                moved=sorted(i for i,j in selection.added if (i,j) not in before))
    return json.loads(json.dumps(plan)),updated,rows,parent


def validate(plan):
    check(plan==r.read(ROOT/"plan.json"),"line fit manifest")
    info = r.read(ROOT/"fit.json")["info"]
    old = r.read(baseline.ROOT/"fit.json")["info"]
    raw = CHILD.read_bytes()
    check(raw[24:56].hex()==plan["inputs"][str(r.MODEL)] and
          raw[56:88].hex()==plan["recipe"]==info["recipe_id"] and
          raw[88:120].hex()==plan["parent"]==info["parent_id"] and
          baseline.prior.identity(CHILD)==info["adapter_id"],"line fit lineage")
    check(all(info[k]==old[k] for k in ("rank","targets","steps","target_kv","target_init",
          "metal_int8_rows","metal_fp32_rows","protected_rows","metal_int4_rows")) and
          abs(float(info["initial_nll"])-float(old["initial_nll"]))<1e-5 and
          0<float(info["training_nll"])<float(info["initial_nll"]) and
          0<=float(info["max_drift"])<1e-4,"matched fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,payload,_,path = build()
    print(len(plan["excluded"]),len(plan["moved"]),flush=True)
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,CHILD,"--seed","101",*fit.FLAGS,
                                       "--target-init","--parent",path],input=payload,timeout=600)
        info = dict(line.split("\t") for line in raw.decode().splitlines())
        save(ROOT/"fit.json",dict(seconds=monotonic()-start,info=info))
    print(validate(plan))
