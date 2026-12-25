"""Cross activation and vocabulary projection precision at witnessed token decisions."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.live_scores import trial, fit, cases
from experiments.contract_probe import batch_encode


def check_score(case,row):
    if any(type(row[k]) not in (int,float) or not math.isfinite(row[k]) for k in ("target","other","margin")):
        raise ValueError("invalid scores")
    if row["target"]-row["other"]!=row["margin"] or row["margin"]==0:
        raise ValueError("ambiguous or inconsistent margin")
    if type(row["token"])!=int or row["token"]!=case["target" if row["margin"]>0 else "other"]:
        raise ValueError("winner contradicts scores")


def reference(a):
    spec,_,panels,fresh=trial.design(a)
    digest=trial.old.prior.evaluate.check_protocol(spec,a.out,a.model)
    if trial.judge(a.out,spec,digest,panels,fresh)!=fit.read(a.out,"results"):
        raise ValueError("changed joint evaluation")
    records={b:fit.read(a.out,b) for b in fit.BACKENDS}
    probes=cases(records,fresh)
    tasks={t.name:(k,t) for k,v in fresh.items() for t in v if t.name in probes}
    if set(tasks)!=set(probes):
        raise ValueError("wrong probe coverage")
    measured={}
    for b in ("cpu","float","metal"):
        data=fit.read(a.samples,b)
        if (data["backend"]!=b or data["model"]!=spec["model"] or data["joint"]!=digest or
                data["probes"]!=probes or data["release"] is not False):
            raise ValueError("wrong observation identity")
        measured[b]=data["observations"]
        if set(measured[b])!=set(trial.ARMS):
            raise ValueError("incomplete arm coverage")
        for arm,samples in measured[b].items():
            if set(samples)!={"solo","batch"}:
                raise ValueError("incomplete layout coverage")
            for layout,table in samples.items():
                if set(table)!=set(probes):
                    raise ValueError("incomplete observations")
                for name,row in table.items():
                    case=probes[name]
                    check_score(case,row)
                    if layout=="batch" and b in records:
                        group="fresh_"+tasks[name][0]
                        trace=records[b]["trials"][arm]["entries"][group]["traces"][name]
                        expected=case["prefix"]+[row["token"]]
                        if [p[0] for p in trace[:len(expected)]]!=expected:
                            raise ValueError("changed decision prefix or winner")
    return spec,digest,probes,tasks,measured


def explain(a):
    spec,digest,probes,tasks,live=reference(a)
    paths=[a.source/"varied",a.replay,a.out]
    arms={"base":"base",spec["varied"]:"varied",spec["protected"]:"protected",digest:"joint"}
    names=sorted(probes)
    prompts=[tasks[name][1].prompt for name in names]
    tokens=batch_encode(a.build,a.model,prompts)
    rows=[]
    for name,prompt in zip(names,prompts,strict=True):
        ids=tokens[prompt]+probes[name]["prefix"]
        rows.append([len(ids),*ids,probes[name]["target"]])
    watch=sorted({p["other"] for p in probes.values()})
    result={}
    for label,flags in (("qq",[]),("qf",["--float-output"]),("fq",["--float-body"]),
                        ("ff",["--float-body","--float-output"])):
        cmd=[a.build/"slie","explain-sequences",a.model,*flags,
             *(x for token in watch for x in ("--watch",str(token))),*(p/"repair.slie" for p in paths)]
        output=subprocess.check_output(cmd,input=fit.exp.lines(rows),text=True,timeout=300)
        seen=set()
        result[label]={name:{} for name in names}
        for r in csv.DictReader(io.StringIO(output),delimiter="\t"):
            i=int(r["row"])
            arm=arms[r["adapter"]]
            if (not 0<=i<len(names) or (i,arm) in seen or int(r["target"])!=rows[i][-1]
                    or int(r["position"])!=rows[i][0]):
                raise ValueError("incorrect score replay")
            seen.add((i,arm))
            name=names[i]
            target=float(r["target_after"])
            other=float(r["score_"+str(probes[name]["other"])])
            observed=dict(target=target,other=other,margin=target-other,token=int(r["predicted"]))
            check_score(probes[name],observed)
            result[label][name][arm]=observed
        if len(seen)!=len(arms)*len(names):
            raise ValueError("missing precision scores")
    summary={}
    for name in names:
        summary[name]={}
        for arm in trial.ARMS:
            measured={b:entry[arm]["batch"][name] for b,entry in live.items()}
            margins={label:r[name][arm]["margin"] for label,r in result.items()}
            for label,b in (("qq","cpu"),("ff","float")):
                row=result[label][name][arm]
                if (row["token"]!=measured[b]["token"] or
                        max(abs(row[k]-measured[b][k]) for k in ("target","other"))>1e-3):
                    raise ValueError("CPU replay differs from serving")
            summary[name][arm]=dict(**margins,metal=measured["metal"]["margin"],
                layout_delta={b:entry[arm]["solo"][name]["margin"]-measured[b]["margin"]
                              for b,entry in live.items()},
                float_metal_delta=measured["float"]["margin"]-measured["metal"]["margin"])
    return dict(summary=summary,raw=result,release=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","trial","replay","out","samples"):
        p.add_argument(key,type=Path)
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    print(json.dumps(explain(p.parse_args()),indent=2,allow_nan=False))
