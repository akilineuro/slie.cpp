"""Compare free generation with an exact one-token intervention on a rejected head."""
import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import plain_validation as trial
from experiments.audit_signed import check_trace
from experiments.mask_constants import prove

exp,read = trial.exp,trial.read
OPEN = " ("


def branches(engine,slot,tasks,token):
    results = {}
    for i in range(0,len(tasks),24):
        pending = {engine._submit(slot,t.prompt+OPEN,exp.LIMIT-1):t for t in tasks[i:i+24]}
        traces = {k:[[token,OPEN.encode().hex(),None]] for k in pending}
        for _ in range(512):
            if not pending:
                break
            for ev in engine.tick():
                task = pending[ev.id]
                trace = traces[ev.id]
                if ev.generated!=len(trace) or ev.generated>=exp.LIMIT:
                    raise ValueError("invalid continuation length")
                trace.append([ev.token,ev.piece.hex(),ev.finish])
                if b"\n" in ev.piece or ev.finish:
                    if not ev.finish and not engine.cancel(ev.id):
                        raise ValueError("cancellation failed")
                    results[task.name] = trace
                    del pending[ev.id]
        if pending or any(engine.stats()[k] for k in ("active","queued","reserved","resident")):
            raise ValueError("continuations failed to drain")
    return results


def assess(task,trace):
    text = b"".join(bytes.fromhex(e[1]) for e in trace)
    line,sep,_ = text.partition(b"\n")
    row = dict(line=line.decode(errors="replace"),ended=bool(sep) or trace[-1][2]=="stop",tokens=len(trace))
    check_trace(row,trace)
    return dict(**row,proof=prove(task,row),trace=trace)


def compare(tasks,free,forced,token):
    names = {t.name for t in tasks}
    if len(names)!=len(tasks) or set(free)!=names or set(forced)!=names:
        raise ValueError("task coverage")
    rows = {}
    for t in tasks:
        left,right = free[t.name],forced[t.name]
        if not left or not right or max(len(left),len(right))>exp.LIMIT or right[0]!=[token,OPEN.encode().hex(),None]:
            raise ValueError("invalid branch")
        if left[0][0]==token and left!=right:
            raise ValueError("natural opening did not reproduce")
        rows[t.name] = dict(free=assess(t,left),forced=assess(t,right))
    passed = {arm:{n for n,r in rows.items() if r[arm]["proof"]["status"]=="correct"}
              for arm in ("free","forced")}
    a,b = passed.values()
    return dict(free=len(a),forced=len(b),wins=sorted(b-a),losses=sorted(a-b)),rows


def evaluate(ending,source,model,build):
    spec = trial.protocol(ending,source)
    if (spec!=read(source,"protocol") or not read(source,"fit").get("replayed")
            or trial.judge(ending,source)!=read(source,"results") or read(source,"results")["passed"] is not False):
        raise ValueError("expected rejected replay")
    head = source/"child.slie"
    blob = head.read_bytes()
    with model.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=spec["model"]:
            raise ValueError("wrong model")
    if (hashlib.sha256(blob[:-32]).digest()!=blob[-32:] or blob[24:56].hex()!=spec["model"]
            or blob[-32:].hex()!=spec["adapters"]["child"] or blob[88:120].hex()!=spec["adapters"]["ending"]):
        raise ValueError("wrong head")
    token, = exp.encode(build,model,OPEN)
    bank = trial.cohort(source)
    tasks = sum(bank.values(),[])
    for t in tasks:
        if exp.encode(build,model,t.prompt+OPEN)!=exp.encode(build,model,t.prompt)+[token]:
            raise ValueError("retokenized prompt")
    report = {}
    for backend in trial.old.BACKENDS:
        with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
            slot = engine._stage(head,spec["adapters"]["child"],spec["adapters"]["ending"])
            rows,free = trial.old.prior.measure(engine,slot,tasks)
            if rows!=read(source,backend)["child"] or free!=read(source,backend+"-traces")["child"]:
                raise ValueError("free generation changed")
            forced = branches(engine,slot,tasks,token)
        results = {}
        for label,group in bank.items():
            summary,details = compare(group,*({t.name:events[t.name] for t in group} for events in (free,forced)),token)
            results[label] = dict(summary=summary,details=details)
            print(backend,label,summary,flush=True)
        report[backend] = results
    return dict(protocol=spec,opening=token,report=report,release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("ending","source","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    result=evaluate(args.ending,args.source,args.model,args.build)
    if args.audit:
        if result!=read(args.out,"opening"):
            raise ValueError("replay mismatch")
    else:
        exp.save(args.out/"opening.json",result)
