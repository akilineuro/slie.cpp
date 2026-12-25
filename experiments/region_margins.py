"""Teacher-forced operator diagnostics for the public synthetic region contracts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.scoped_release import (ROOT, BASE, FRESH, SCOPE, ContractScope, Engine, banks, batch_encode,
                                        measure as generate, summary, vocab, save)

DEVELOPMENT = ("combine_amber", "merge_silver", "unify_violet", "apply_ochre",
               "join_clover", "handle_flax", "compare_oak", "fold_hazel")


def cases():
    return [vocab.Task(name+"__"+t.name.split("__")[1],t.left,t.right,t.target)
            for name in DEVELOPMENT for t in vocab.training()[39:42]]


def parse(text, expected, digest):
    reader = csv.DictReader(text.splitlines(),delimiter="\t")
    result = []
    for i,(task,position,token) in enumerate(expected):
        base,after = next(reader,None),next(reader,None)
        for arm,r in (("base",base),(digest,after)):
            if (not r or r["adapter"]!=arm or int(r["row"])!=i or
                    int(r["position"])!=position or int(r["target"])!=token):
                raise ValueError("unexpected operator trace")
        if base["predicted"]!=after["base_top"] or base["target_before"]!=after["target_before"]:
            raise ValueError("frozen score mismatch")
        before = float(after["target_before"])-float(after["base_top_before"])
        adjusted = float(after["target_after"])-float(after["predicted_after"])
        if not all(math.isfinite(v) and v<=0 for v in (before,adjusted)):
            raise ValueError("invalid logit deficit")
        result.append(dict(name=task.name,op=task.target,before=before,after=adjusted,
                           base_correct=int(base["predicted"])==token,
                           adapted_correct=int(after["predicted"])==token))
    if next(reader,None) is not None:
        raise ValueError("extra operator trace")
    return result


def measure(path):
    tasks = cases()
    model = ROOT/"models/qwen.gguf"
    texts = [(t.prompt+" "+t.left," "+t.target) for t in tasks]
    ids = batch_encode(ROOT/"build",model,[s for prefix,op in texts for s in (prefix,prefix+op)])
    expected,lines = [],[]
    for t,(prefix,op) in zip(tasks,texts,strict=True):
        row = ids[prefix+op]
        if ids[prefix]!=row[:-1]:
            raise ValueError("operator must be one token")
        expected.append((t,len(row)-1,row[-1]))
        lines.append(" ".join(map(str,[len(row)-1,*row]))+"\n")
    raw = subprocess.check_output([ROOT/"build/slie","explain-sequences",model,path],
                                  input="".join(lines),text=True,timeout=180)
    digest = hashlib.sha256(path.read_bytes()[:-32]).hexdigest()
    return dict(adapter=digest,operators=parse(raw,expected,digest))


def compare_slot(table,model,digest,slot,bank,tasks):
    """Each comparison bank must have exactly one expected route."""
    if not tasks or (slot==0)!=(table is None) or (slot==0)!=(digest==BASE):
        raise ValueError("invalid comparison handle")
    supported = slot!=0 and not bank.endswith("_controls")
    for t in tasks:
        match = table is not None and table.supports(
            t.prompt,model=model,adapter=digest,scope=SCOPE)
        if match!=supported:
            raise ValueError("unexpected comparison route")
    return slot if supported else 0


def compare(previous,trial,backend="cpu"):
    """Cross-check both fitted heads on identical fresh bitwise prompts."""
    def load(directory,key):
        return json.loads((directory/(key+".json")).read_text())
    if load(previous,"training")!=load(trial,"training"):
        raise ValueError("training decisions changed")
    a,b = (load(d,"protocol") for d in (previous,trial))
    if (a["model"]!=b["model"] or a.get("repair_gap",.25)!=.25 or b["repair_gap"]!=1.
            or any(a["banks"][k]!=b["banks"][k] for k in ("fit","fit_controls"))):
        raise ValueError("training protocol changed")
    groups = banks(FRESH)
    evaluation = load(trial,"evaluation")
    results = {}
    with Engine(ROOT/"models/qwen.gguf",slots=2048,concurrency=24,backend=backend,
                kv_format="bf16" if backend=="metal" else "fp32") as worker:
        handles = [(None,BASE,0)]
        for d in (previous,trial):
            digest = load(d,"candidate")["digest"]
            table = ContractScope.from_prompts(b["model"],digest,SCOPE,
                                               [t.prompt for t in groups["fit"][:3]])
            handles.append((table,digest,worker._stage(d/"local.slie",digest,BASE)))
        for bank in ("primary","confirmation","primary_controls","confirmation_controls"):
            tasks = groups[bank]
            if [t.prompt for t in tasks]!=[row["prompt"] for row in b["banks"][bank]]:
                raise ValueError("different evaluation prompts")
            entries = []
            for table,digest,slot in handles:
                handle = compare_slot(table,b["model"],digest,slot,bank,tasks)
                entries.append(generate(worker,handle,tasks))
            traces = evaluation["traces"][bank]
            if bank.endswith("_controls") and not entries[0]==entries[1]==entries[2]:
                raise ValueError("different arithmetic fallback")
            if backend=="cpu" and (entries[0]!=traces["base"] or entries[2]!=traces["scoped"]):
                raise ValueError("release traces did not reproduce")
            results[bank] = {label:summary(tasks,entry) for label,entry in
                             zip(("base","default","unit"),entries,strict=True)}
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="adapter or previous run directory for paired comparisons")
    parser.add_argument("output",type=Path)
    parser.add_argument("--compare",type=Path,help="unit-gap trial directory")
    parser.add_argument("--backend",choices=["cpu","metal"],default="cpu")
    args = parser.parse_args()
    if args.backend!="cpu" and not args.compare:
        parser.error("operator diagnostics require CPU")
    save(args.output,compare(args.source,args.compare,args.backend) if args.compare else measure(args.source))
