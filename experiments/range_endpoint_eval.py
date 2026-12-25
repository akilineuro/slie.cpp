"""Verify the eighth adapter's files, repair evidence and complete generated answers."""
from collections import Counter
import hashlib
import json
import math
import struct

from experiments import range_growth as growth,range_growth_eval as prior
from experiments.range_joint_eval import collect
from experiments.range_retention import BACKENDS,read,results


def capture_counts(payload,train,ordered=False):
    """Count private positions after complete prefix blocks and nested guard packing."""
    rows=[list(map(int,line.split())) for line in payload.splitlines()]
    if not 0<train<len(rows) or any(len(row)!=row[0]+2 or row[0]<1 for row in rows):
        raise ValueError("expected single-target records")
    if ordered:
        rows.sort(key=lambda row:row[1:])
        train=0
    previous=[]
    packed=positions=i=0
    while i<len(rows):
        row=rows[i]
        prefix=row[1:-2]
        same=0
        for a,b in zip(prefix,previous):
            if a!=b:
                break
            same+=1
        previous=prefix
        if i>=train:
            while i+1<len(rows) and rows[i+1][0]>rows[i][0] and rows[i+1][1:len(rows[i])]==rows[i][1:]:
                packed+=1
                i+=1
        positions+=rows[i][0]-(same//64)*64
        i+=1
    return 2*packed,2*positions


def verify_factors(parent,child):
    if len(parent)<152 or len(parent)!=len(child) or parent[:56]!=child[:56] or parent[:8]!=b"SLIEPOS2":
        raise ValueError("wrong adapter shape or model")
    h,v,rank,alpha=struct.unpack_from("<IIIf",parent,8)
    output=120+4*h*rank
    if (not h or v<=60 or not rank or alpha!=rank or len(parent)!=output+4*v*rank+32
            or child[output:-32]!=parent[output:-32]):
        raise ValueError("modified output weights or dimensions")
    owners={}
    for t in (11,60):
        row=struct.unpack_from(f"<{rank}f",parent,output+4*t*rank)
        if row.count(1.)!=1 or row.count(0.)!=rank-1:
            raise ValueError("expected one owned punctuation component")
        owners[t]=row.index(1.)
    weights=memoryview(parent)[output:-32].cast("f")
    for token,component in owners.items():
        if any(x!=0 for i,x in enumerate(weights[component::rank]) if i!=token):
            raise ValueError("punctuation component shared by another output")
    moved=set()
    for i in range(rank):
        start=120+4*h*i
        end=start+4*h
        if not all(map(math.isfinite,struct.unpack_from(f"<{h}f",child,start))):
            raise ValueError("nonfinite component")
        if parent[start:end]!=child[start:end]:
            moved.add(i)
    if len(moved)!=2 or moved!=set(owners.values()):
        raise ValueError("wrong input projections changed")


def recipe(payload,count,stats,ordered=False):
    prefix=f"project-v1/{count}/dual-q8-float-v1/positive-v1/margin-v1/q8/fp32/r1/a1/gap0.25/sweeps1024\n"
    digest=hashlib.sha256(prefix.encode()+payload).hexdigest()
    digest=hashlib.sha256(f"refit-rectified-v1/{stats['parent_id']}/{digest}".encode()).hexdigest()
    mode="prefixes" if ordered else "replay"
    digest=hashlib.sha256(f"pack-{mode}-v1/{digest}".encode()).hexdigest()
    if stats.get("active_qr")=="1":
        revision=2 if int(stats.get("max_qr_passes",32))>32 else 1
        digest=hashlib.sha256(f"active-qr-v{revision}/{digest}".encode()).hexdigest()
    return digest


def check(a,spec):
    payload=growth.encode(a,spec)
    if (read(a.dest/"protocol.json")!=json.loads(json.dumps(spec))
            or (a.dest/"input.txt").read_bytes()!=payload):
        raise ValueError("experiment input changed")
    parent=(a.growth/"growth.slie").read_bytes()
    child=(a.dest/"endpoint.slie").read_bytes()
    stats=read(a.dest/"fit.json")
    count,total=len(spec["guards"]),len(spec["train"])
    ordered=spec.get("pack_prefixes",False)
    packed,positions=capture_counts(payload,total,ordered)
    digest=recipe(payload,count,stats,ordered)
    required=dict(parent_id=spec["parent"],adapter_id=child[-32:].hex(),recipe_id=digest,
                  protected_targets=str(2*count),targets=str(2*total),examples=str(count+total),
                  capture_positions=str(positions),
                  dual_precision="1",positive_margin="1",refit_rank="11")
    required["packed_prefixes" if ordered else "packed_replays"]=str(packed)
    if (("packed_replays" if ordered else "packed_prefixes") in stats
            or any(stats.get(k)!=v for k,v in required.items()) or child[56:88].hex()!=digest
            or parent[-32:].hex()!=spec["parent"] or child[88:120]!=parent[-32:]
            or any(hashlib.sha256(blob[:-32]).digest()!=blob[-32:] for blob in (parent,child))
            or not 0<=float(stats["max_protected_logit_drift"])<=1e-5
            or not 0<float(stats["training_nll"])<float(stats["initial_nll"])<math.inf
            or not 0<int(stats["rectified_limits"])<=4*count
            or not 0<=int(stats["protected_rank"])<=min(896,2*count)):
        raise ValueError("invalid lineage, training loss or replay metrics")
    verify_factors(parent,child)
    return stats


def crossing(diff):
    """Which single measured score change would reverse the pairwise order?"""
    margin=diff["old_lead"]
    comma=-diff["old_change"]
    bracket=diff["new_change"]
    if not math.isclose(comma+bracket-margin,diff["new_lead"],abs_tol=1e-6):
        raise ValueError("inconsistent score difference")
    if bracket>margin and comma>margin:
        return "either"
    if bracket>margin:
        return "bracket"
    if comma>margin:
        return "comma"
    return "combined_or_tied"


def regressions(cases,parent,child,required,guards,disagreements):
    lost=[]
    for c,before,after in zip(cases,parent,child,strict=True):
        if c not in required or after["ok"]:
            continue
        if not before["ok"]:
            lost.append(dict(case=c,decision="inherited",coverage="inherited"))
            continue
        diff=prior.decisions.fork(before["trace"],after["trace"])
        if not diff:
            raise ValueError("loss without changed tokens")
        if diff["decision"]=="earlier_close":
            diff["crossing"]=crossing(diff)
        k=diff["position"]
        coverage=("replayed" if (c,k) in guards else "disputed" if (c,k) in disagreements
                  else "outside_replay")
        lost.append(dict(case=c,coverage=coverage,**diff))
    return lost


def parent_record(a,spec,b,i):
    # New panels were collected as fresh generations in the preceding trial.
    latest=len(spec["history"])-1
    if "ninth" in spec:
        if i==latest:
            return a.ninth/f"{b}-parent.json"
        latest-=1
    if "sibling" in spec:
        if i==latest:
            return a.eighth/f"{b}-parent.json"
        latest-=1
    label="child" if i==latest else f"history{i}"
    return a.growth/f"{b}-{label}.json"


def score(a,spec,b):
    report=prior.score(a,spec,b)
    correct=set()
    failures=[]
    for i,(cases,limit) in enumerate(spec["history"]):
        parent=read(parent_record(a,spec,b,i))
        child=read(a.dest/f"{b}-history{i}.json")
        correct |= results(child,cases)
        failures.extend(regressions(cases,parent,child,set(spec["required"][b]),
                                    set(spec["guards"]),set(spec["disagreements"])))
    if sorted(row["case"] for row in failures)!=report["lost"]:
        raise ValueError("regression coverage mismatch")
    report["regressions"]=failures
    if "ninth" in spec:
        from experiments.range_digits_eval import audit
        report["comparison"]=audit(a,spec,b)
    elif "sibling" in spec:
        from experiments.range_early_eval import audit
        report["comparison"]=audit(a,spec,b)
        prior_losses=set(spec["prior_losses"][b])
        report["restored"]=sorted(prior_losses&correct)
        report["still_lost"]=sorted(prior_losses-correct)
        report["other_losses"]=sorted(set(report["lost"])-prior_losses)
    openings={c for c,k in spec["opening_controls"]}
    report["opening_controls"]=[len(openings&correct),len(openings)]
    report["by_target"]={token:dict(Counter(d["status"] for d in report["decisions"]
                                            if d["want"]==token)) for token in (",","]")}
    return report


def paired(reports):
    """Count identical repairs and regressions rather than matching totals."""
    cpu,metal=reports["cpu"],reports["metal"]
    def positions(report):
        return {(row["case"],row["position"]) for row in report["regressions"]
                if row["coverage"]=="outside_replay" and row["decision"]=="earlier_close"}
    def fixed(report):
        return {row["case"] for row in report["decisions"] if row["status"]=="complete"}
    if cpu["groups"].keys()!=metal["groups"].keys():
        raise ValueError("unmatched transfer panels")
    gains={name:sorted(set(group["gains"])&set(metal["groups"][name]["gains"]))
           for name,group in cpu["groups"].items()}
    return dict(common_repairs=sorted(fixed(cpu)&fixed(metal)),
                common_losses=sorted(set(cpu["lost"])&set(metal["lost"])),
                common_early_positions=sorted(positions(cpu)&positions(metal)),
                common_gains=gains)


def fingerprint(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(a,spec,backend):
    files=["protocol.json","input.txt","fit.json","endpoint.slie"]
    labels=[f"history{i}" for i in range(len(spec["history"]))]+["base","parent","child"]
    files.extend(f"{backend}-{label}.json" for label in labels)
    return dict(backend=backend,files={name:fingerprint(a.dest/name) for name in files})


def verify_manifest(a,spec,backend):
    if read(a.dest/f"{backend}-manifest.json")!=manifest(a,spec,backend):
        raise ValueError("generation record changed since collection")


def run(a,spec):
    stats=check(a,spec)
    if a.action=="audit":
        for b in BACKENDS:
            verify_manifest(a,spec,b)
        reports={b:score(a,spec,b) for b in BACKENDS}
        print(json.dumps(dict(passed=all(v["passed"] for v in reports.values()),reports=reports,paired=paired(reports)),indent=2))
    else:
        collect(a,spec,stats,spec["history"],a.growth/"growth.slie",a.dest/"endpoint.slie")
        with (a.dest/f"{a.action}-manifest.json").open("x") as f:
            json.dump(manifest(a,spec,a.action),f)
