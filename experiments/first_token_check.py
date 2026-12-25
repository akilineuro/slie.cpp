"""Audit whether a frozen positive adapter can change a missed canonical first token."""
import argparse
import hashlib
from pathlib import Path
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import mixed_contracts as trial
exp=trial.exp


def edited_tokens(artifact,checkpoint,adapter):
    data=artifact.read_bytes()
    if (data[:8] not in (b"SLIEPOS1",b"SLIEPOS2") or data[24:56].hex()!=checkpoint
            or data[-32:].hex()!=adapter or hashlib.sha256(data[:-32]).digest()!=data[-32:]):
        raise ValueError("not the expected positive adapter")
    width,vocab,rank,scale=struct.unpack_from("<IIIf",data,8)
    if (not 0<rank<=min(width,vocab) or scale!=rank or (rank==1)!=(data[:8]==b"SLIEPOS1")
            or len(data)!=152+4*rank*(width+vocab)):
        raise ValueError("invalid rank or extent")
    outputs={}
    for i,(v,) in enumerate(struct.iter_unpack("<f",data[120+4*rank*width:-32])):
        if not v:
            continue
        col=i%rank
        if v!=1 or col in outputs or i//rank in outputs.values():
            raise ValueError("invalid positive projection")
        outputs[col]=i//rank
    if len(outputs)!=rank:
        raise ValueError("missing projection")
    return sorted(outputs.values())


def inspect(root,model,build):
    spec=trial.read(root,"protocol")
    digest=trial.read(root,"fit")["adapter_id"]
    if exp.protocol(model)["model"]!=spec["model"]:
        raise ValueError("wrong model")
    file=root/"sequence.slie"
    edits=edited_tokens(file,spec["model"],digest)
    print("edited tokens",edits,flush=True)
    refs={}
    for t in trial.FRESH:
        prefix=exp.encode(build,model,t.prompt)
        tokens=exp.encode(build,model,t.prompt+exp.answer(t)+"\n")
        if tokens[:len(prefix)]!=prefix:
            raise ValueError("unstable boundary")
        refs[t.name]=tokens[len(prefix)]
    result=dict(edits=edits,reference=refs,adapter=digest,backends={})
    for b in ("metal","cpu"):
        first={}
        with exp.Engine(model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
            for k,slot in (("base",0),("mixed",engine._stage(file,digest,exp.BASE))):
                first[k]={}
                for i in range(0,len(trial.FRESH),24):
                    pending={engine._submit(slot,t.prompt,1):t.name for t in trial.FRESH[i:i+24]}
                    for _ in range(32):
                        for e in engine.tick():
                            if not e.finish or e.generated!=1:
                                raise ValueError("unexpected token")
                            first[k][pending.pop(e.id)]=dict(token=e.token,piece=e.piece.hex())
                        if not pending:
                            break
                    if pending or any(engine.stats()[key] for key in ("resident","reserved","queued","active")):
                        raise ValueError("incomplete batch")
        blocked=[]
        for n,ref in refs.items():
            base,mixed=(first[k][n]["token"] for k in ("base","mixed"))
            if mixed!=base and mixed not in edits:
                raise ValueError("new winner outside positive projection")
            if ref!=base and ref not in edits:
                blocked.append(n)
        result["backends"][b]=dict(first=first,blocked=blocked)
        for g,tasks in trial.GROUPS.items():
            if g.endswith("controls"):
                continue
            print(b,g,"canonical starts unavailable",sum(t.name in blocked for t in tasks),
                  "base",sum(first["base"][t.name]["token"]==refs[t.name] for t in tasks),
                  "mixed",sum(first["mixed"][t.name]["token"]==refs[t.name] for t in tasks))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    args=parser.parse_args()
    exp.save(args.root/"first.json",inspect(args.root,args.model,args.build))
