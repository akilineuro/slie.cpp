"""Check whether adding the sun projection biases subtraction when operands swap."""
import argparse
import hashlib
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.operand_order import prev,fit,crossed,prior
from experiments.extension_scores import factors,embedded
from experiments import token_traces

TOKEN = 7015


def disable(path,digest,parent):
    raw,h,v,r = factors(path)
    if raw[-32:].hex()!=digest or raw[88:120].hex()!=parent or r!=5 or v<=TOKEN:
        raise ValueError("unexpected extension")
    weights = struct.unpack_from("<5f",raw,120+4*r*(h+TOKEN))
    if weights!=(0.,0.,0.,0.,1.):
        raise ValueError("unexpected output assignment")
    start=120+4*h*(r-1)
    if not any(raw[start:start+4*h]):
        raise ValueError("already disabled")
    blob=bytearray(raw)
    blob[start:start+4*h]=bytes(4*h)
    blob[56:88]=hashlib.sha256(b"diagnostic-only/zero-sun/"+raw[-32:]).digest()
    blob[-32:]=hashlib.sha256(blob[:-32]).digest()
    return blob


def cases():
    groups={}
    for noun in ("carnation","iris","lilac","tulip"):
        for tag,left,right in (("first","sun_bits","moon_bits"),("second","moon_bits","sun_bits"),
                               ("absent","earth_bits","mars_bits")):
            for suffix,fn,rule,symbols in (("math","amount_",prev.ORIGINAL,prev.ARITH),
                                           ("flags","derive_",crossed.CHANGED["flags"],None)):
                k=tag+"_"+suffix
                groups.setdefault(k,[]).extend(crossed.make(fn+noun,left,right,k,rule,
                                                            *([] if symbols is None else [symbols])))
    return groups


def verify(data,protocol,tasks):
    entries=data["entries"]
    if data["protocol"]!=protocol or set(entries)!={"on","off"}:
        raise ValueError("unexpected ablation")
    metrics={k:prior.score(tasks,v) for k,v in entries.items()}
    changes={}
    for group,batch in tasks.items():
        off,on=(entries[k][group] for k in ("off","on"))
        delta=prev.delta({group:off},{group:on})
        differences=[]
        for t in batch:
            before,after=(arm["traces"][t.name] for arm in (off,on))
            if before==after:
                continue
            if len(before)!=len(after) and before[:min(len(before),len(after))]==after[:min(len(before),len(after))]:
                raise ValueError("missing end event")
            index=next(i for i,(l,r) in enumerate(zip(before,after)) if l!=r)
            # Both heads see identical prefixes until the first divergent token.
            if after[index][:2]!=[TOKEN,"2073756e"] or before[index][0]==TOKEN:
                raise ValueError("unexpected first divergent token")
            differences.append(dict(name=t.name,position=index,previous=before[index][0]))
        changes[group]=dict(delta=delta,first=differences)
    return dict(metrics=metrics,changes=changes)


def run(a):
    source=a.source/"head"
    spec=fit.read(source,"protocol")
    candidate=source/"repair.slie"
    digest=prev.check(spec,source,a.model)
    parent=spec["varied"]
    if embedded(a.parent,candidate)!=(parent,digest,[481,TOKEN]):
        raise ValueError("unexpected parent")
    tasks=cases()
    blob=disable(candidate,digest,parent)
    protocol=dict(model=spec["model"],parent=parent,on=digest,off=blob[-32:].hex(),release=False,
                  tests={k:[vars(t) for t in batch] for k,batch in tasks.items()})
    if a.action=="run":
        a.dest.mkdir(mode=0o700)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"diagnostic.slie"
            path.write_bytes(blob)
            for b in fit.BACKENDS:
                entries={}
                with fit.exp.Engine(a.model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
                    for arm,file in (("off",path),("on",candidate)):
                        slot=engine._stage(file,protocol[arm],parent)
                        entries[arm]={k:crossed.measure(engine,slot,batch) for k,batch in tasks.items()}
                        engine._retire(slot)
                fit.exp.save(a.dest/(b+".json"),dict(backend=b,protocol=protocol,entries=entries))
                print(b,"done",flush=True)
    report={}
    for b in fit.BACKENDS:
        data=fit.read(a.dest,b)
        if data["backend"]!=b:
            raise ValueError("wrong backend")
        token_traces.audit(a.build/"slie",a.model,data["entries"],fit.exp.LIMIT)
        report[b]=verify(data,protocol,tasks)
    if a.action=="run":
        fit.exp.save(a.dest/"results.json",report)
    elif report!=fit.read(a.dest,"results"):
        raise ValueError("ablation changed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("parent",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("action",choices=("run","audit"))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    run(p.parse_args())
