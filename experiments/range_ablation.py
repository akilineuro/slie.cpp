"""Replace only the joint closing-bracket projection with its prior value."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_joint as joint,range_joint_eval as ev
from experiments.range_retention import r,results,read
from experiments.range_decisions import validate,WATCH


def restore(parent,child,token=60):
    if (child[:8]!=b"SLIEPOS2" or len(parent)!=len(child) or child[:56]!=parent[:56]
            or child[88:120]!=parent[-32:] or
            any(hashlib.sha256(raw[:-32]).digest()!=raw[-32:] for raw in (parent,child))):
        raise ValueError("unexpected projection lineage")
    width,vocab,rank = struct.unpack_from("<III",child,8)
    offset = 120+width*rank*4
    if (not 0<=token<vocab or len(child)!=152+4*rank*(width+vocab)
            or child[offset:-32]!=parent[offset:-32]):
        raise ValueError("inconsistent output weights")
    mapping = struct.unpack_from(f"<{rank}f",child,offset+token*rank*4)
    if mapping.count(1.)!=1 or mapping.count(0.)!=rank-1:
        raise ValueError("missing output component")
    j = mapping.index(1.)
    start = 120+j*width*4
    end = start+width*4
    if child[start:end]==parent[start:end]:
        raise ValueError("projection unchanged")
    buf = bytearray(child[:-32])
    buf[start:end] = parent[start:end]
    tag = b"restore-close-v1/" if token==60 else f"restore-token-v1/{token}/".encode()
    buf[56:88] = hashlib.sha256(tag+child[-32:]+parent[-32:]).digest()
    buf[88:120] = child[-32:]
    return bytes(buf)+hashlib.sha256(buf).digest()


def collect(a,spec,raw):
    folder = a.dest/"restore"
    folder.mkdir(exist_ok=True)
    prefix = r.chat_prompt([dict(role="system",content=r.SYSTEM)],generation=False)
    with tempfile.TemporaryDirectory() as tmp,r.Engine(a.model,backend=a.action,
            kv_format="bf16" if a.action=="metal" else "fp32",public_prefix=prefix,
            public_prefix_special=True,slots=4096,concurrency=16) as engine:
        path = Path(tmp)/"diagnostic.slie"
        path.write_bytes(raw)
        version = engine._stage(path,raw[-32:].hex(),raw[88:120].hex())
        panels = [(f"history{i}",cases,48) for i,cases in enumerate(joint.HISTORY)]
        panels.append(("child",sum(spec["fresh"].values(),[]),spec["max_fresh"]))
        for label,cases,limit in panels:
            rows = r.evaluate(engine,version,cases,max_tokens=limit,watch=WATCH)
            print(a.action,label,len(results(rows,cases)),flush=True)
            with (folder/f"{a.action}-{label}.json").open("x") as f:
                json.dump(dict(digest=raw[-32:].hex(),rows=rows),f)
        if not engine._retire(version):
            raise RuntimeError("retire failed")
        stats = engine.stats()
        if stats["reserved"]!=64 or stats["resident"]!=64 or stats["active"] or stats["queued"]:
            raise RuntimeError("unexpected final pool state")


def run(a,spec):
    ev.check(a,spec)
    raw = restore((a.previous/"copy.slie").read_bytes(),(a.dest/"joint.slie").read_bytes())
    if a.action=="audit":
        from experiments.range_ablation_eval import compare
        print(json.dumps({b:compare(a,spec,b,raw[-32:].hex()) for b in joint.BACKENDS},indent=2))
    elif a.action in joint.BACKENDS:
        collect(a,spec,raw)
    else:
        raise ValueError("choose cpu, metal or audit")


if __name__=="__main__":
    a = joint.arguments()
    spec = joint.design(a)
    a.dest = a.destination
    run(a,spec)
