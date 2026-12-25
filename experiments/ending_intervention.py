"""Calibrate one output projection on known failures. No held-out claims or release."""
import argparse
import csv
import io
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import selective_gate as gate
from experiments.ablate_feedback import rescale
from experiments.operator_branches import CASE

exp,read = gate.exp,gate.read
MARGIN = .25


def multiplier(pairs):
    if not pairs or not all(0<=gap<math.inf and 0<lift<math.inf for gap,lift in pairs):
        raise ValueError("invalid margin calibration")
    factor = max((gap+MARGIN)/lift for gap,lift in pairs)
    if not 1<factor<=2:
        raise ValueError("outside intervention range")
    return struct.unpack("<f",struct.pack("<f",factor))[0]


def calibrate(source,model,build):
    tasks = gate.GROUPS["unlimited"]
    ids = [gate.old.encode(build,model,t,True) for t in tasks]
    token, = exp.encode(build,model,")\n")
    raw = subprocess.check_output([build/"slie","explain-sequences",model,source/"gated.slie"],
            input=exp.lines([[len(row)-2,*row[1:]] for row in ids]),text=True,timeout=180)
    rows = list(csv.DictReader(io.StringIO(raw),delimiter="\t"))
    spec = read(source,"protocol")
    if len(rows)!=2*len(ids):
        raise ValueError("missing calibration row")
    pairs = []
    for i,record in enumerate(ids):
        a,b = rows[2*i:2*i+2]
        for arm,row,rank in (("base",a,0),(spec["adapters"]["gated"],b,6)):
            gate.validate(row,rank)
            if (row["adapter"]!=arm or int(row["row"])!=i or int(row["position"])!=len(record)-2
                    or int(row["target"])!=token or record[-1]!=token):
                raise ValueError("wrong target")
        if a["predicted"]!=b["predicted"] or a["predicted_after"]!=b["predicted_after"]:
            raise ValueError("expected unchanged competing token")
        pairs.append((float(b["predicted_after"])-float(b["target_before"]),
                      float(b["target_after"])-float(b["target_before"])))
    return dict(factor=multiplier(pairs),margin=MARGIN,token=token,rows=rows)


def run(signed,feedback,source,out,model,build):
    spec = gate.manifest(feedback,source,model)
    if read(source,"protocol")!=spec or read(source,"results")["passed"] is not False:
        raise ValueError("unverified source")
    evidence = calibrate(source,model,build)
    original = spec["adapters"]["gated"]
    blob = rescale(source/"gated.slie",original,evidence["token"],evidence["factor"])
    names = [n for group in read(signed,"protocol")["training"].values() for n in group]
    tasks = gate.FRESH+[gate.prior.CASES[n] for n in names]
    if len(set(t.name for t in tasks))!=len(tasks) or len(names)!=16:
        raise ValueError("training coverage")
    digest = blob[-32:].hex()
    exp.save(out/"plan.json",dict(model=spec["model"],original=original,diagnostic=digest,
             evidence=evidence,training=names,scope="feedback only",release=False))
    print("factor",evidence["factor"],flush=True)
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"diagnostic.slie"
        path.write_bytes(blob)
        for backend in gate.old.BACKENDS:
            with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
                slot = engine._stage(path,digest,exp.BASE)
                rows,traces = gate.old.prior.measure(engine,slot,tasks)
            after = gate.old.correct(rows,tasks,traces)
            old = read(source,backend)
            logged = read(source,backend+"-traces")
            before = gate.old.correct(old["gated"],gate.FRESH,logged["gated"])
            base = gate.old.correct(old["base"],gate.FRESH,logged["base"])
            fresh = after-set(names)
            summary = dict(repairs=len(after.intersection(names)),wins=sorted(fresh-before),
                           losses=sorted(before-fresh),base_losses=sorted(base-fresh),
                           recovered=CASE in after,
                           groups={g:sum(t.name in fresh for t in ts) for g,ts in gate.GROUPS.items()})
            report[backend] = dict(summary=summary,rows=rows,traces=traces)
            print(backend,summary,flush=True)
    exp.save(out/"ending.json",report)


def reproduce(source,out,model,build):
    plan = read(out,"plan")
    evidence = calibrate(source,model,build)
    if (plan["release"] is not False or plan["scope"]!="feedback only"
            or evidence!=plan["evidence"] or plan["model"]!=exp.protocol(model)["model"]
            or plan["original"]!=read(source,"protocol")["adapters"]["gated"]):
        raise ValueError("changed calibration")
    blob = rescale(source/"gated.slie",plan["original"],evidence["token"],evidence["factor"])
    if blob[-32:].hex()!=plan["diagnostic"]:
        raise ValueError("different projection")
    return blob


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("signed","feedback","source","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    run(**vars(parser.parse_args()))
