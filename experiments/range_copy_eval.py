"""Verify artifact ownership, complete-answer retention and first-number transfer."""
import hashlib
import json
import math
import struct

from experiments import range_copy as trial
from experiments.range_retention import read, results, r


def check(a,spec):
    if read(a.output/"protocol.json")!=json.loads(json.dumps(spec)):
        raise ValueError("protocol mismatch")
    data,count = trial.encode(a,spec)
    if data!=(a.output/"input.txt").read_bytes():
        raise ValueError("training input changed")
    parent = (a.work/"child.slie").read_bytes()
    child = (a.output/"copy.slie").read_bytes()
    stats = read(a.output/"fit.json")
    prefix = f"project-v1/{count}/dual-q8-float-v1/positive-v1/sequence-margin-v1/gap0.25/guard1/sweeps1024\n"
    recipe = hashlib.sha256(prefix.encode()+data).hexdigest()
    recipe = hashlib.sha256(f"extend-sequence-v1/{parent[-32:].hex()}/{recipe}".encode()).hexdigest()
    if stats.get("active_qr")=="1":
        version = 2 if int(stats.get("max_qr_passes",32))>32 else 1
        recipe = hashlib.sha256(f"active-qr-v{version}/{recipe}".encode()).hexdigest()
    rank = int(stats["sequence_rank"])
    if (child[:16]!=parent[:16] or rank!=10 or stats["examples"]!="121"
            or stats["dual_precision"]!="1" or stats["positive_margin"]!="1"
            or struct.unpack_from("<If",child,16)!=(rank,float(rank))
            or child[24:56]!=parent[24:56] or child[56:88].hex()!=recipe or child[88:120]!=parent[-32:]
            or stats["recipe_id"]!=recipe or stats["adapter_id"]!=child[-32:].hex()
            or stats["parent_id"]!=parent[-32:].hex() or child[-32:]!=hashlib.sha256(child[:-32]).digest()
            or len(child)!=152+rank*4*(896+151936)
            or child[120:120+896*8]!=parent[120:120+896*8]
            or stats["targets"]!="84" or stats["guarded_targets"]!="6480"
            or stats["protected_targets"]!="6480" or stats["parent_rank"]!="2"
            or int(stats["added_rank"])!=rank-2 or float(stats["max_protected_logit_drift"])!=0
            or not .99999<=float(stats["min_guard_margin"])<math.inf
            or not 0<=float(stats["training_nll"])<float(stats["initial_nll"])<math.inf):
        raise ValueError("adapter, lineage or training check failed")
    old = memoryview(parent)[120+896*8:-32].cast("f")
    new = memoryview(child)[120+896*4*rank:-32].cast("f")
    additions = {}
    for token in range(151936):
        row = new[token*rank:(token+1)*rank]
        if row[:2]!=old[2*token:2*token+2]:
            raise ValueError("modified parent output")
        for j,v in enumerate(row[2:],2):
            if v and (v!=1 or j in additions or token in additions.values()
                      or not 15<=token<=24 or token==21):
                raise ValueError("unexpected output ownership")
            if v:
                additions[j]=token
    if len(additions)!=rank-2:
        raise ValueError("missing output component")
    return stats


def starts(rows):
    return {tuple(row[k] for k in ("start","length","hit")) for row in rows
            if row["text"].startswith("["+str(row["start"])+", ")}


def judge(required,old,training,openings,base,parent,child):
    gains = child-(base|parent)
    lost = (base|parent)-child
    passed = (required<=old and training<=openings and not lost and
              any(i>=64 for i,n,h in gains) and any(n!=8 for i,n,h in gains))
    return dict(passed=passed,required=len(required),lost=sorted(required-old),history=len(old),
                repaired_openings=len(training&openings),repaired_answers=len(training&old),
                base=len(base),parent=len(parent),child=len(child),
                gains=sorted(gains),fresh_lost=sorted(lost))


def errors(rows, cases):
    """Partition verified failures by exact list shape, keeping truncations separate."""
    passed = results(rows,cases)
    counts = dict(correct=len(passed),skip_first=0,extra_last=0,missing_last=0,
                  shifted=0,truncated=0,other=0)
    for row,case in zip(rows,cases,strict=True):
        if case in passed:
            continue
        if row["finish"]=="length":
            counts["truncated"] += 1
            continue
        i,n,_ = case
        for label,start,end in (("skip_first",i+1,i+n),("extra_last",i,i+n+1),
                                ("missing_last",i,i+n-1),("shifted",i+1,i+n+1)):
            if row["text"]==str(list(range(start,end))):
                counts[label] += 1
                break
        else:
            counts["other"] += 1
    return counts


def score(a,spec,backend):
    by_case = {}
    def load(label,cases):
        rows = read(a.output/f"{backend}-{label}.json")
        if label.startswith("history"):
            by_case.update(zip(cases,rows,strict=True))
        return results(rows,cases),starts(rows)
    old = set()
    openings = set()
    for i,panel in enumerate(trial.history):
        hits,opened = load(f"history{i}",panel)
        old |= hits
        openings |= opened
    controls = [load(k,spec["fresh"]) for k in ("base","parent","child")]
    report = judge(set(spec["required"][backend]),old,set(spec["train"]),openings,
                   *(pair[0] for pair in controls))
    report["training_shapes"] = errors([by_case[k] for k in spec["train"]],spec["train"])
    new = set(spec["fresh"][:32])
    report["new_starts"] = [dict(openings=len(new&o),answers=len(new&h)) for h,o in controls]
    rows = read(a.output/f"{backend}-child.json")
    report["child_by_length"] = {
        n:errors([row for row in rows if row["length"]==n],
                 [case for case in spec["fresh"] if case[1]==n])
        for n in (4,8,12)}
    return report


def run(a,spec):
    stats = check(a,spec)
    if a.action=="audit":
        reports = {b:score(a,spec,b) for b in trial.prior.BACKENDS}
        print(json.dumps(dict(passed=all(x["passed"] for x in reports.values()),reports=reports),indent=2))
        return
    prefix = r.chat_prompt([dict(role="system",content=r.SYSTEM)],generation=False)
    with r.Engine(a.model,backend=a.action,kv_format="bf16" if a.action=="metal" else "fp32",
                  public_prefix=prefix,public_prefix_special=True,slots=4096,concurrency=16) as engine:
        parent = engine._stage(a.work/"child.slie",stats["parent_id"],read(a.work/"fit.json")["parent_id"])
        child = engine._stage(a.output/"copy.slie",stats["adapter_id"],stats["parent_id"])
        panels = [(f"history{i}",child,cases) for i,cases in enumerate(trial.history)]
        panels += [(k,v,spec["fresh"]) for k,v in (("base",0),("parent",parent),("child",child))]
        for label,version,cases in panels:
            rows = r.evaluate(engine,version,cases)
            print(a.action,label,len(results(rows,cases)),len(starts(rows)),flush=True)
            with (a.output/f"{a.action}-{label}.json").open("x") as f:
                json.dump(rows,f)
        if not engine._retire(child) or not engine._retire(parent):
            raise RuntimeError("failed to retire staged versions")
    print(score(a,spec,a.action))
