"""Recompute transfer decisions and compare token, byte and semantic checks."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.region_transfer import PAIRS, ROOT, SCOPE, POLICY, ContractScope, groups, assess, save
from experiments.scoped_release import encode, continuation


def read(folder,key):
    return json.loads((folder/(key+".json")).read_text())


def checks(batch,rows,entry):
    totals = Counter()
    for t in batch:
        start,*tokens = rows[t.name]
        expected = continuation(t).encode()
        events = entry["traces"][t.name]
        candidate = b"".join(bytes.fromhex(h) for _,h,_ in events[:len(tokens)-start])
        correct = entry["rows"][t.name]["ok"]
        totals["correct" if correct else "unverified"] += 1
        for method,passed in (("first",events[0][0]==tokens[start]),
                              ("exact",candidate==expected),
                              ("lf",candidate.startswith(expected) and
                               not candidate[len(expected):].strip(b"\n"))):
            if passed:
                totals[method+("_correct" if correct else "_unverified")] += 1
    return totals


def audit(cpu,metal):
    tasks = groups()
    model = ROOT/"models/qwen.gguf"
    with model.open("rb") as f:
        model_id = hashlib.file_digest(f,"sha256").hexdigest()
    plans = [read(path,"plan") for path in (cpu,metal)]
    if dict(plans[0],backend="metal")!=plans[1]:
        raise ValueError("backend plan mismatch")
    table = ContractScope.from_prompts(model_id,plans[0]["adapter"],SCOPE,
              [t.prompt for k in PAIRS for t in tasks[k][:3]])
    expected = dict(model=model_id,adapter=table.adapter,policy=POLICY,scope=SCOPE,
                    contracts=sorted(x.hex() for x in table.keys),
                    prompts={k:[t.prompt for t in batch] for k,batch in tasks.items()})
    inputs = {k:encode(tasks[k],model,ROOT/"build") for k in PAIRS}
    report = {}
    for backend,folder,plan in zip(("cpu","metal"),(cpu,metal),plans,strict=True):
        if plan!=dict(expected,backend=backend):
            raise ValueError("plan mismatch")
        totals,metrics = Counter(),{}
        for label,batch in tasks.items():
            record = read(folder,label)
            metrics[label] = assess(label,batch,record["base"],record["expanded"])
            if label in inputs:
                totals.update(checks(batch,inputs[label],record["expanded"]))
        passed = (not any(r["losses"] for r in metrics.values())
                  and all(metrics[k]["gains"] for k in PAIRS if k!="original"))
        if read(folder,"results")!=dict(passed=passed,metrics=metrics):
            raise ValueError("inconsistent transfer result")
        report[backend] = dict(checks=totals,passed=passed)
    return dict(backends=report,passed=all(r["passed"] for r in report.values()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cpu","metal","output"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    result = audit(args.cpu,args.metal)
    print(result)
    save(args.output,result)
