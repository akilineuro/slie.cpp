"""Compare the first token of verified base answers on CPU Q8 under two frozen fits."""
import argparse
import csv
import io
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import retention_feedback as trial

exp,read = trial.exp,trial.read


def validate(row,rank):
    for label in ("base_top","predicted","target"):
        before,after = [float(row[label+s]) for s in ("_before","_after")]
        raw = row[label+"_terms"]
        values = list(map(float,raw.split(","))) if raw else []
        if (len(values)!=rank or not all(map(math.isfinite,[before,after,*values]))
            or not math.isclose(before+sum(values),after,rel_tol=1e-6,abs_tol=1e-6)):
            raise ValueError("inconsistent component contributions")
    if (float(row["predicted_after"])<max(float(row["target_after"]),float(row["base_top_after"]))
        or float(row["base_top_before"])<max(float(row["predicted_before"]),float(row["target_before"]))):
        raise ValueError("invalid winning score")


def explain(signed,confirmation,grouped,out,model,build):
    spec = trial.manifest(grouped,out,model)
    tasks = {**trial.CASES,**{t.name:t for t in trial.FRESH}}
    base = {**trial.previous(signed,confirmation,grouped,"cpu"),**read(out,"cpu")["base"]}
    report = read(out,"results")["summary"]["cpu"]
    requested = set(report["losses"])
    for group in report["groups"].values():
        requested.update(group["losses"])
    recovered = set(report["recovered"])
    names = sorted(requested|recovered)
    records = []
    for n in names:
        t = tasks[n]
        if trial.prove(t,base[n])["status"]!="correct":
            raise ValueError("unverified target")
        ids = exp.encode(build,model,t.prompt)
        full = exp.encode(build,model,t.prompt+base[n]["line"]+"\n")
        if full[:len(ids)]!=ids or len(full)<=len(ids):
            raise ValueError("unstable target")
        records.append([len(ids),*full[:len(ids)+1]])
    raw = subprocess.check_output([build/"slie","explain-sequences",model,grouped/"grouped.slie",
                                   out/"guarded.slie"],input=exp.lines(records),text=True,timeout=300)
    rows = list(csv.DictReader(io.StringIO(raw),delimiter="\t"))
    if len(rows)!=len(names)*3:
        raise ValueError("missing explanation")
    ranks = [0,int(read(grouped,"grouped-fit")["sequence_rank"]),int(read(out,"guarded-fit")["sequence_rank"])]
    cases = {}
    for i,n in enumerate(names):
        triplet = rows[3*i:3*i+3]
        for r,rank,identity in zip(triplet,ranks,["base",spec["adapters"]["grouped"],spec["adapters"]["guarded"]],strict=True):
            validate(r,rank)
            if (r["adapter"]!=identity or int(r["row"])!=i or int(r["position"])!=records[i][0]
                or int(r["target"])!=records[i][-1] or r["base_top"]!=triplet[0]["predicted"]
                or r["target_before"]!=triplet[0]["target_after"]):
                raise ValueError("wrong explanation identity")
        cases[n] = dict(status="lost" if n in requested else "recovered",rows=triplet)
    return cases


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("signed","confirmation","grouped","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    args = parser.parse_args()
    details = explain(**vars(args))
    exp.save(args.out/"explanations.json",details)
    for name,item in details.items():
        print(name,item["status"],*[bytes.fromhex(row["piece_hex"]) for row in item["rows"]])
