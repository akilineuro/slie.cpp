"""Compare output heads at the first token of each lost fresh trajectory."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import joint_replay as trial
from experiments.contract_probe import batch_encode


def divergence(correct,failed):
    for i,(a,b) in enumerate(zip(correct,failed)):
        if a[0]!=b[0]:
            return [t[0] for t in correct[:i]],a[0],b[0]
    raise ValueError("no token divergence")


def probes(records,groups):
    result=[]
    for backend,data in records.items():
        for k,tasks in groups.items():
            rows={arm:r["entries"]["fresh_"+k] for arm,r in data["trials"].items()}
            for t in tasks:
                if rows["joint"]["rows"][t.name]["ok"]:
                    continue
                for arm in trial.ARMS[:-1]:
                    if rows[arm]["rows"][t.name]["ok"]:
                        prefix,target,other=divergence(rows[arm]["traces"][t.name],
                                                       rows["joint"]["traces"][t.name])
                        result.append(dict(backend=backend,name=t.name,arm=arm,prompt=t.prompt,
                                           prefix=prefix,target=target,other=other))
    return result


def run(a):
    spec,_,panels,fresh=trial.design(a)
    digest=trial.old.prior.evaluate.check_protocol(spec,a.out,a.model)
    if trial.judge(a.out,spec,digest,panels,fresh)!=trial.fit.read(a.out,"results"):
        raise ValueError("changed release decision")
    records={b:trial.fit.read(a.out,b) for b in trial.fit.BACKENDS}
    cases=probes(records,fresh)
    if not cases:
        return []
    encoded=batch_encode(a.build,a.model,[r["prompt"] for r in cases])
    targets=[]
    for row in cases:
        ids=encoded[row.pop("prompt")]+row["prefix"]
        targets.append([len(ids),*ids,row["target"]])
    paths=[a.source/"varied",a.replay,a.out]
    arms={"base":"base",spec["varied"]:"varied",spec["protected"]:"protected",digest:"joint"}
    watched=sorted({r["other"] for r in cases})
    output=subprocess.check_output([a.build/"slie","explain-sequences",a.model,
                    *(v for i in watched for v in ("--watch",str(i))),*(p/"repair.slie" for p in paths)],
                    input=trial.fit.exp.lines(targets),text=True,timeout=300)
    for row in csv.DictReader(io.StringIO(output),delimiter="\t"):
        i=int(row["row"])
        if not 0<=i<len(cases):
            raise ValueError("invalid row")
        sample=cases[i]
        head=arms[row["adapter"]]
        if int(row["position"])!=targets[i][0] or int(row["target"])!=sample["target"] or head in sample:
            raise ValueError("unmatched comparison")
        margin=float(row["target_after"])-float(row["score_"+str(sample["other"])])
        shift=float(row["target_after"])-float(row["target_before"])
        terms=[float(v) for v in row["target_terms"].split(",") if v]
        if not math.isfinite(margin) or not math.isclose(sum(terms),shift,abs_tol=1e-5):
            raise ValueError("inconsistent target shift")
        sample[head]=dict(winner=int(row["predicted"]),margin=margin,shift=shift)
    for sample in cases:
        if not all(arm in sample for arm in trial.ARMS):
            raise ValueError("missing head")
        sample["reproduced_q8"]=(sample[sample["arm"]]["winner"]==sample["target"] and
                                 sample["joint"]["winner"]==sample["other"])
    return cases


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","trial","replay","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    print(json.dumps(run(parser.parse_args()),indent=2,allow_nan=False))
