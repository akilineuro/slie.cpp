"""Derive editable rows independently from Q8 scores, then compare every factor byte."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

from repair_rows import PRIOR, ARMS, plan, read, SEEDS, SOURCE, base, payload, b, t, check
from audit_factor_freeze import scores, evaluate, extra, compare, verify


def masks(raw, rows, repairs, parent_id):
    expected = {(i,pos):tokens[pos] for i,(start,*tokens) in enumerate(rows[:repairs])
                for pos in range(start,len(tokens))}
    predictions = {}
    for line in raw.splitlines()[1:]:
        i,pos,key,target,winner,_,_ = line.split("\t")
        if key!=parent_id or int(i)>=repairs:
            continue
        where = int(i),int(pos)
        check(where not in predictions and expected.get(where)==int(target),"invalid repair alignment")
        predictions[where] = int(winner)
    check(expected and expected.keys()==predictions.keys(),"missing repair scores")
    return dict(target=set(expected.values()), missed={v for k,v in expected.items() if v!=predictions[k]})


def verify_rows(parent,child,fit,arm,allowed,data,epochs,count):
    check(arm in ARMS and fit["frozen_factor"]=="a" and fit["row_policy"]==
          ("targets" if arm=="target" else "missed"), "policy mismatch")
    for raw in (parent,child):
        check(raw[:8]==b"SLIEOUT1" and sha256(raw[:-32]).digest()==raw[-32:], "artifact checksum")
    width,vocab,rank,alpha = struct.unpack_from("<IIIf",parent,8)
    check(rank==alpha==4 and parent[:56]==child[:56] and
          len(parent)==len(child)==152+4*rank*(width+vocab), "incompatible shape")
    check(parent[-32:]==child[88:120] and parent[-32:].hex()==fit["parent_id"] and
          child[-32:].hex()==fit["adapter_id"], "parent or child ID")
    desc = f"redirect-v1/distill-v1/kl0.02/top1/{count}/slie-fit-v1/q8/fp32/r4/a4/seed42/lr0.05/clip1/epochs{epochs}\n"
    original = sha256((desc+data).encode()).hexdigest()
    frozen = sha256(f"freeze-a-v1/{parent[-32:].hex()}/{original}".encode()).hexdigest()
    recipe = sha256(f"{arm}-rows-v1/{frozen}".encode()).digest()
    check(recipe==child[56:88] and recipe.hex()==fit["recipe_id"], "wrong recipe")
    stride = rank*4
    start = 120+width*stride
    check(parent[120:start]==child[120:start], "input factor changed")
    check(allowed and min(allowed)>=0 and max(allowed)<vocab and
          int(fit["selected_rows"])==len(allowed), "mask coverage")
    changed = {i for i in range(vocab) if
               parent[start+i*stride:start+(i+1)*stride]!=child[start+i*stride:start+(i+1)*stride]}
    check(changed and changed<=allowed, "unexpected output row")
    return sorted(changed)


def audit(root, seed):
    out = root/str(seed)
    spec = plan(seed)
    check(read(out/"plan.json")==json.loads(json.dumps(spec)), "input drift")
    previous = spec["previous"]
    prior = previous["prior"]
    old = prior["prior"]
    src = old["source"]
    original = PRIOR/str(seed)
    first = read(SOURCE/str(seed)/"result.json")
    parent = (SOURCE/str(seed)/"redirect.slie").read_bytes()
    check(sha256(parent).hexdigest()==first["digest"], "parent artifact changed")
    reports = {"parent": first["fit"]}
    records = {"parent": read(original/"parent.json")}
    history = read(base.PREVIOUS/str(seed)/"original-20/result.json")
    records["parent"].update(answers=first["answers"], blind=read(b.BLIND/f"{seed}.json")["siblings"],
                             after=history["before"], probe=read(base.PREVIOUS/str(seed)/"before.json")["answers"])
    data = payload(prior)
    rows = b.encode(src)
    repairs = len(src["repairs"])
    raw = (out/"scores.tsv").read_text()
    allowed = masks(raw,rows,repairs,first["fit"]["adapter_id"])
    changed = {}
    for arm in ("both","freeze-a"):
        reports[arm] = read(original/arm/"fit.json")
        child = (original/arm/"child.slie").read_bytes()
        vocab = verify(parent,child,reports[arm],arm,data,20,16)
        records[arm] = read(original/f"{arm}.json")
        if arm=="both":
            records[arm].update(history)
        check(sha256(child).hexdigest()==records[arm]["digest"],"baseline mismatch")
    for arm,rec in records.items():
        result = read(out/f"{arm}.json")
        check(rec["digest"]==result["digest"],"reserve source mismatch")
        rec.update(result)
    for arm in ARMS:
        path = out/f"{arm}.slie"
        if not path.exists():
            check("no training improvement" in (out/f"{arm}.log").read_text() and
                  not (out/f"{arm}.json").exists() and not (out/f"{arm}-fit.json").exists(),"absent candidate")
            continue
        fit = reports[arm] = read(out/f"{arm}-fit.json")
        b.validate_fit(fit,first["fit"]["adapter_id"],repairs,16)
        check(fit["replay_lanes"]=="4","wrong lanes")
        changed[arm] = verify_rows(parent,path.read_bytes(),fit,arm,allowed[arm],data,20,16)
        records[arm] = read(out/f"{arm}.json")
        check(t.digest(path)==records[arm]["digest"],"evaluation mismatch")
    drift = scores(raw,rows,repairs,reports,vocab)
    historical, = (r["results"] for r in map(json.loads,(PRIOR/"audit.jsonl").read_text().splitlines())
                   if r["seed"]==seed)
    result = {}
    for arm,record in records.items():
        flags, swapped = evaluate(old,record)
        flags["page"] = extra(prior["held"],record["held"])
        flags["task"] = extra(previous["fresh"],record["fresh"])
        flags["node"] = extra(spec["reserve"],record["reserve"])
        check(sum(map(len,flags.values()))==533, "evaluation coverage")
        if arm=="parent":
            before,swap0 = flags,swapped
        changes = {k:compare(before[k],v) for k,v in flags.items()}
        if arm not in ARMS:
            check({k:v for k,v in changes.items() if k!="node"}==historical[arm]["changes"],"historical drift")
        cpu = extra(src["source"]["banks"]["second"],record["cpu"])
        result[arm] = dict(changes=changes, gains=sum(g for g,l in changes.values()),
                           losses=sum(l for g,l in changes.values()), node=sum(flags["node"]),
                           second=sum(flags["second"]), cpu=sum(cpu), swaps=compare(swap0,swapped),
                           differences=sum(a!=v for a,v in zip(cpu,flags["second"],strict=True)),
                           max_nll_delta=drift[arm],steps=int(reports[arm]["steps"]) if arm!="parent" else 0)
    for arm in set(ARMS)-set(result):
        result[arm] = dict(rejected=True)
    return dict(seed=seed, allowed={k:sorted(v) for k,v in allowed.items()}, changed=changed, results=result)


if __name__=="__main__":
    for seed in SEEDS:
        print(json.dumps(audit(Path(sys.argv[1]),seed)),flush=True)
