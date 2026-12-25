"""Verify free first-line answers across held-out instruction families without running code."""
import argparse
import ast
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_signed import check_trace
from experiments.wording import TEST,ARITH,exp,read,groups
from experiments.wording_readout import ARMS,validate
from experiments.mask_constants import prove

HEADS = ("base",*ARMS,"guarded")
BANKS = (*TEST,"control")


def status(t,row):
    if t.target not in ARITH:
        return prove(t,row)
    if not row["ended"]:
        return dict(status="unfinished")
    text = row["line"].strip(" \t")
    if len(text)>256 or not text.isascii() or "#" in text:
        return dict(status="unsupported")
    try:
        node = ast.parse(text,mode="eval").body
    except (SyntaxError,ValueError):
        return dict(status="unsupported")
    if not (isinstance(node,ast.BinOp) and isinstance(node.left,ast.Name) and isinstance(node.right,ast.Name)
            and {node.left.id,node.right.id}=={t.left,t.right} and type(node.op) in (ast.Add,ast.Sub,ast.Mult)):
        return dict(status="unsupported")
    # These six ordered expressions take distinct values across the three operations
    # and both subtraction directions at 3 and 2, except for commutative swaps.
    a,b = (3,2) if node.left.id==t.left else (2,3)
    got = {ast.Add:a+b,ast.Sub:a-b,ast.Mult:a*b}[type(node.op)]
    expected = {"+":5,"-":1,"*":6}[t.target]
    if got!=expected:
        return dict(status="wrong",x=3,y=2,got=got,expected=expected)
    return dict(status="correct")


def check(t,line):
    return status(t,dict(line=line,ended=True))["status"]=="correct"


def measure(engine,slot,tasks):
    records,traces = {},{}
    for i in range(0,len(tasks),24):
        records.update(exp.generate(engine,slot,tasks[i:i+24],verify=check,trace=traces))
    if any(engine.stats()[k] for k in ("active","queued","resident","reserved")):
        raise ValueError("requests did not drain")
    return dict(rows=records,traces=traces)


def summary(batch,entry):
    rows,traces = entry["rows"],entry["traces"]
    names = {t.name for t in batch}
    if set(rows)!=names or set(traces)!=names or len(batch)!=len(names):
        raise ValueError("coverage mismatch")
    passed,wrong,unknown = set(),{},[]
    triples = {}
    for t in batch:
        r = rows[t.name]
        check_trace(r,traces[t.name])
        proof = status(t,r)
        ok = proof["status"]=="correct"
        if (r["ok"] is not ok or type(r["ended"]) is not bool or type(r["tokens"]) is not int
                or not 1<=r["tokens"]<=exp.LIMIT):
            raise ValueError("incorrect result")
        if ok:
            passed.add(t.name)
        elif proof["status"]=="wrong":
            wrong[t.name]=proof
        else:
            unknown.append(t.name)
        triples.setdefault(t.name.rsplit("_",1)[0],[]).append(ok)
    if any(len(v)!=3 for v in triples.values()):
        raise ValueError("incomplete signature")
    return dict(correct=len(passed),triples=sum(all(v) for v in triples.values()),wrong=wrong,
                unknown=unknown,passed=sorted(passed))


def run(out,backend,arm,model):
    data=read(out,"protocol")
    validate(data)
    report={}
    with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        digest,slot=exp.BASE,0
        if arm!="base":
            info=read(out,arm+"-fit")
            digest=info["stats"]["adapter_id"]
            if info["arm"]!=arm or info["release"] is not False:
                raise ValueError("wrong candidate")
            slot=engine._stage(out/(arm+".slie"),digest,exp.BASE)
        for key in BANKS:
            tasks=groups()[key]
            entry=measure(engine,slot,tasks)
            metrics=summary(tasks,entry)
            report[key]=dict(**entry,metrics=metrics)
            print(backend,arm,key,metrics["correct"],metrics["triples"],len(metrics["unknown"]),flush=True)
    exp.save(out/(backend+"-"+arm+".json"),dict(report=report,backend=backend,adapter=digest,release=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("backend",choices=("cpu","metal"))
    parser.add_argument("arm",choices=HEADS)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    run(**vars(parser.parse_args()))
