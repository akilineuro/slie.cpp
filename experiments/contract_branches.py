"""Isolate operator selection and completion errors with controlled Qwen prefixes."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.contract_probe import banks,FORMS,exp,read,prove
from experiments.audit_signed import check_trace


def prefix(task,row,force):
    return FORMS[row["form"]]+task.left+(" "+task.target if force else "")


def finish(task,row,force,trace):
    start = prefix(task,row,force)
    text = b"".join(bytes.fromhex(e[1]) for e in trace)
    line,sep,_ = text.partition(b"\n")
    suffix = dict(line=line.decode(errors="replace"),ended=bool(sep) or trace[-1][2]=="stop",tokens=len(trace))
    check_trace(suffix,trace)
    limit = exp.LIMIT-(row["first"]-row["prompt_tokens"]+int(force))
    if len(trace)>limit or (not sep and trace[-1][2]!="stop" and len(trace)!=limit):
        raise ValueError("invalid continuation length")
    result = dict(line=start+suffix["line"],ended=suffix["ended"])
    return dict(**result,trace=trace,proof=prove(task,result))


def generate(engine,slot,batch,force):
    results = []
    for i in range(0,len(batch),24):
        pending = {}
        for task,row in batch[i:i+24]:
            count = exp.LIMIT-(row["first"]-row["prompt_tokens"]+int(force))
            key = engine._submit(slot,task.prompt+prefix(task,row,force),count)
            pending[key] = (task,row,[],len(results))
            results.append(None)
        for _ in range(512):
            if not pending:
                break
            for ev in engine.tick():
                task,row,trace,index = pending[ev.id]
                if ev.generated!=len(trace)+1 or ev.prompt_tokens!=row["first"]+int(force):
                    raise ValueError("unstable prefix or event")
                trace.append([ev.token,ev.piece.hex(),ev.finish])
                if b"\n" in ev.piece or ev.finish:
                    if not ev.finish and not engine.cancel(ev.id):
                        raise ValueError("cancellation failed")
                    results[index] = finish(task,row,force,trace)
                    del pending[ev.id]
        if pending or any(engine.stats()[k] for k in ("active","queued","reserved","resident")):
            raise ValueError("branch did not drain")
    return results


def summarize(batch,natural,forced):
    counts = {}
    for (task,row),a,b in zip(batch,natural,forced,strict=True):
        group = row["bank"]+"_"+row["form"]
        c = counts.setdefault(group,Counter())
        if a!=finish(task,row,False,a["trace"]) or b!=finish(task,row,True,b["trace"]):
            raise ValueError("stale result")
        selected = a["trace"][0][0]==row["ids"][row["first"]]
        if selected and a["trace"][1:]!=b["trace"]:
            raise ValueError("same operator changed continuation")
        c["selected"]+=selected
        c["natural"]+=a["proof"]["status"]=="correct"
        c["forced"]+=b["proof"]["status"]=="correct"
        c["forced_wrong"]+=b["proof"]["status"]=="wrong"
        c["forced_unverified"]+=b["proof"]["status"] in ("unfinished","unsupported")
        c["wrong_after_selection"]+=selected and a["proof"]["status"]=="wrong"
        c["rescued"]+=a["proof"]["status"]!="correct" and b["proof"]["status"]=="correct"
        c["lost"]+=a["proof"]["status"]=="correct" and b["proof"]["status"]!="correct"
    return {k:dict(v) for k,v in counts.items()}


def paired(data,crossed=False):
    batch = []
    for (label,task,form),r in zip(((k,t,f) for k,v in banks(crossed).items() for t in v for f in FORMS),
                                   data["rows"],strict=True):
        if ((label,task.name,task.target,task.prompt,form)!=(r["bank"],r["name"],r["target"],r["prompt"],r["form"])
                or not 0<r["prompt_tokens"]<r["first"]<len(r["ids"])
                or r["ids"][r["first"]]!=data["watched"][task.target]):
            raise ValueError("invalid contract row")
        batch.append((task,r))
    return batch


def run(source,out,backend,model):
    data = read(out,"protocol")
    info = read(source,"raised")["stats"]
    if info["adapter_id"]!=data["adapter"]:
        raise ValueError("unexpected adapter")
    batch = paired(data)
    with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        head = engine._stage(source/"raised.slie",info["adapter_id"],info["parent_id"])
        natural = generate(engine,head,batch,False)
        forced = generate(engine,head,batch,True)
    summary = summarize(batch,natural,forced)
    print(summary,flush=True)
    exp.save(out/(backend+".json"),dict(adapter=data["adapter"],natural=natural,forced=forced,summary=summary,release=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("backend",choices=("cpu","metal"))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    run(**vars(parser.parse_args()))
