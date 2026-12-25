"""Offline operation selection and code generation on synthetic integer masks."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.probe_instruction_cues import groups,q,check
from experiments.analyze_operator_choices import parse,OPS
from experiments.token_traces import vocabulary,audit_answers

# Only this fixed rubric is available to the selector. It sees no task
# identifier, split, other options' instructions or ground-truth labels.
RUBRIC = """# Select a bitwise operator for two integer masks.
# Keep bits present in both masks.
result = x & y
# Keep bits present in either mask, including both.
result = x | y
# Keep bits present in one mask but not both.
result = x ^ y
"""
NAMES = {"^":"exclusive OR","&":"AND","|":"OR"}
SCOPE = "synthetic-mask-intent"
TRAIN = [t for group in groups() for t in group]


def prompt(description):
    return RUBRIC+"# "+description+"\nresult = x"


def code_task(signature,op):
    return (op,*signature,"Return the bitwise "+NAMES[op]+" of these two integers.")


def encode(cli,model,tasks,*,template=prompt):
    texts = [template(t[4]) for t in tasks]
    if len(set(texts))!=len(texts):
        raise ValueError("repeated selector input")
    raw = subprocess.check_output([cli,"tokenize-batch",model],text=True,timeout=60,
        input="".join((p+tail).encode().hex()+"\n" for p in texts for tail in (""," ^"," &"," |")))
    lines = iter(raw.splitlines())
    prefixes,ops = [],{}
    for p in texts:
        prefix = tuple(map(int,next(lines).split()))
        prefixes.append(prefix)
        for op in OPS:
            seq = tuple(map(int,next(lines).split()))
            if not prefix or seq[:-1]!=prefix or ops.setdefault(op,seq[-1])!=seq[-1]:
                raise ValueError("inconsistent selector token boundary")
    if (len(set(prefixes))!=len(prefixes) or next(lines,None) is not None or
            vocabulary(cli,model,ops.values())!={i:(False,(" "+op).encode()) for op,i in ops.items()}):
        raise ValueError("invalid selector tokenization")
    return prefixes,ops


def scores(cli,model,prefixes,ops,candidate=None,metal=True,log=None):
    names = ["base"]
    if candidate is None:
        args = [cli,"score-choices",model]
    else:
        args = [cli,"compare-down",model,"--choices"]
        names.append(candidate.digest)
    if metal:
        args.append("--metal")
    if candidate:
        args.append(candidate.path)
    body = "".join(" ".join(map(str,(len(p),*p,*ops.values())))+"\n" for p in prefixes)
    start = time.monotonic()
    raw = subprocess.check_output(args,input=body,text=True,timeout=600)
    print("scores",metal,len(prefixes),len(names),time.monotonic()-start,flush=True,file=log)
    return parse(raw.splitlines(),names,prefixes,ops,False)


def choose(row):
    if not all(type(row[k]) is float and 0<=row[k]<math.inf for k in OPS):
        raise ValueError("invalid selector loss")
    best = min(OPS,key=row.get)
    if sum(row[k]==row[best] for k in OPS)!=1:
        raise ValueError("ambiguous selector")
    return best


def records(prefixes,ops,first,repeat,expires):
    labels,guards = [],[]
    if len(set(prefixes))!=len(TRAIN):
        raise ValueError("missing or duplicate selection prefix")
    for task,p,a,b in zip(TRAIN,prefixes,first,repeat,strict=True):
        op = choose(a)
        if choose(b)!=op:
            raise ValueError("selection changed on replay")
        for test in {task[0],op}:
            raw = q.canonical(code_task(task[1:4],test)).encode()
            verdict = check(task,raw)
            valid = test==task[0]
            if (q.bit_truth(task,{"raw":raw.hex()}) is not valid or
                    (verdict.status!="equivalent" if valid else not verdict.witness)):
                raise ValueError("unverified decision")
        keep = op==task[0]
        item = q.Repair(SCOPE,expires,len(p),p+(ops[task[0]],),True,True,True,True,replay_only=keep)
        (guards if keep else labels).append(item)
    if not 1<=len(labels)<=64 or not guards:
        raise ValueError("require 1..64 verified errors and at least one control")
    return labels,guards


def fit(build,model,out):
    cli = build/"slie"
    prefixes,ops = encode(cli,model,TRAIN)
    first = scores(cli,model,prefixes,ops)["base"]
    repeat = scores(cli,model,prefixes,ops)["base"]
    if first!=repeat:
        raise ValueError("unreproducible frozen scores")
    labels,guards = records(prefixes,ops,first,repeat,time.time()+1800)
    print("before fit",len(labels),"targets",len(guards),"guards",flush=True)
    with q.Engine(model,slots=512,concurrency=4,q8=False) as engine:
        d = q.Deployment(engine,SCOPE,mode="manual")
        started = time.monotonic()
        c = d.fit_final_down(build/"slie-fit-down",model,out/"selector.slie",
            [d.collect(r) for r in labels],replay_keys=[d.collect(r) for r in guards],
            requested=True,compact=True,training_threads=4)
        elapsed = time.monotonic()-started
        if c.parent!=q.BASE or d.stats()["version"]!=q.BASE or d.stats()["canary"]:
            raise RuntimeError("unexpected release")
        print("fit",c.digest,elapsed,flush=True)
        return dict(first=first,repeat=repeat,digest=c.digest,ops=ops,targets=len(labels),
                    guards=len(guards),fit_seconds=elapsed)


if __name__=="__main__":
    os.environ.setdefault("SLIE_THREADS","4")
    build,model,out = map(Path,sys.argv[1:])
    out.mkdir(mode=0o700,exist_ok=False)
    result = fit(build,model,out)
    (out/"fit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
