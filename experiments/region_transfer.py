"""Offline operand transfer and exact-answer probe audit. No deployment."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.scoped_release import (ROOT, BASE, SCOPE, ContractScope, Engine, Unseen,
    PROBE_NAMES, vocab, probe_tasks, complete_probes, save, measure, summary)

PAIRS = {
    "original": ("incoming_mask","outgoing_mask"),
    "swapped": ("outgoing_mask","incoming_mask"),
    "renamed": ("prior_mask","next_mask"),
    "suffix": ("incoming_bits","outgoing_bits"),
    "short": ("x","y"),
}
POLICY = ("Keep instructions and function names fixed. Require a gain in each changed pair, "
          "no lost answers and exact arithmetic fallback on both CPU and Metal. Offline only.")


def groups():
    sets = {}
    for label,(left,right) in PAIRS.items():
        sets[label] = [vocab.Task(t.name,left,right,t.target) for t in probe_tasks()]
        sets[label+"_controls"] = [Unseen(f"{name}__arithmetic_{j}",left,right,op)
                for name in PROBE_NAMES for j,op in enumerate(vocab.prior.ARITH)]
    if len({t.prompt for batch in sets.values() for t in batch})!=90:
        raise ValueError("overlapping tasks")
    return sets


def select(table,model,digest,slot,label,batch):
    expected = not label.endswith("_controls")
    if not slot or not batch or any(table.supports(t.prompt,model=model,adapter=digest,scope=SCOPE)
                                    !=expected for t in batch):
        raise ValueError("unexpected experimental route")
    return slot if expected else 0


def assess(label,batch,base,expanded):
    a,b = (summary(batch,entry) for entry in (base,expanded))
    if label.endswith("_controls") and base!=expanded:
        raise ValueError("arithmetic trace changed")
    gains = sorted(set(b["passed"])-set(a["passed"]))
    losses = sorted(set(a["passed"])-set(b["passed"]))
    return dict(base=a["correct"],expanded=b["correct"],gains=gains,losses=losses,
                triples=[a["triples"],b["triples"]])


def audit_probes(tasks,probes,entry):
    summary(tasks,entry)
    records = []
    for t,probe in zip(tasks,probes,strict=True):
        if probe.prompt!=t.prompt:
            raise ValueError("probe order mismatch")
        trace = entry["traces"][t.name]
        answer = b"".join(bytes.fromhex(piece) for _,piece,_ in trace[:probe.max_tokens])
        records.append(dict(name=t.name,first=bytes.fromhex(trace[0][1])==b" incoming",
                            exact=answer==probe.expected,correct=entry["rows"][t.name]["ok"]))
    return records


def run(source,out,backend):
    model = ROOT/"models/qwen.gguf"
    metadata = json.loads((source/"candidate.json").read_text())
    protocol = json.loads((source/"protocol.json").read_text())
    digest = metadata["digest"]
    with model.open("rb") as stream:
        identity = hashlib.file_digest(stream,"sha256").hexdigest()
    if (protocol["model"]!=identity or metadata["parent"]!=BASE or metadata["scope"]!=SCOPE
            or protocol["repair_gap"]!=1.):
        raise ValueError("unexpected fit")
    tasks = groups()
    original = ContractScope.from_prompts(identity,digest,SCOPE,
                   [t["prompt"] for t in protocol["banks"]["fit"][:3]])
    expanded = ContractScope.from_prompts(identity,digest,SCOPE,
                   [t.prompt for k in PAIRS for t in tasks[k][:3]])
    for label,batch in tasks.items():
        if any(original.supports(t.prompt,model=identity,adapter=digest,scope=SCOPE)
               !=(label=="original") for t in batch):
            raise ValueError("unexpected original scope")
    out.mkdir()
    save(out/"plan.json",dict(model=identity,adapter=digest,policy=POLICY,backend=backend,
         scope=SCOPE,contracts=sorted(k.hex() for k in expanded.keys),
         prompts={k:[t.prompt for t in batch] for k,batch in tasks.items()}))
    probes = complete_probes(tasks["original"],model,ROOT/"build")
    results = {}
    with Engine(model,backend=backend,concurrency=24,slots=2048,
                kv_format="bf16" if backend=="metal" else "fp32") as engine:
        slot = engine._stage(source/"local.slie",digest,BASE)
        for label,batch in tasks.items():
            handle = select(expanded,identity,digest,slot,label,batch)
            base = measure(engine,0,batch)
            routed = measure(engine,handle,batch)
            save(out/(label+".json"),dict(base=base,expanded=routed))
            results[label] = assess(label,batch,base,routed)
            if label=="original":
                save(out/"checks.json",audit_probes(batch,probes,routed))
            print(label,results[label],flush=True)
    passed = all(not score["losses"] and (key=="original" or key.endswith("_controls")
                 or score["gains"]) for key,score in results.items())
    save(out/"results.json",dict(passed=passed,metrics=results))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--backend",required=True,choices=("cpu","metal"))
    args = parser.parse_args()
    run(args.source,args.out,args.backend)
