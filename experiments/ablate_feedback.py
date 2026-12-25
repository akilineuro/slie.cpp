"""Offline intervention on one positive projection after release rejection."""
import argparse
import hashlib
import math
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import retention_feedback as trial

exp,read = trial.exp,trial.read


def disable(file,digest,token):
    return rescale(file,digest,token,0.)


def rescale(file,digest,token,factor):
    if not 0<=factor<math.inf:
        raise ValueError("invalid projection scale")
    factor, = struct.unpack("<f",struct.pack("<f",factor))
    blob = bytearray(file.read_bytes())
    gated = blob[:8]==b"SLIEGAT1"
    trailer = 40 if gated else 32
    if (len(blob)<120+trailer or blob[:8] not in (b"SLIESGN1",b"SLIEGAT1") or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]
        or blob[-32:].hex()!=digest):
        raise ValueError("wrong signed artifact")
    width,vocab,rank,scale = struct.unpack_from("<IIIf",blob,8)
    if not 0<rank<=min(width,vocab) or scale!=rank or len(blob)!=120+trailer+4*rank*(width+vocab):
        raise ValueError("shape mismatch")
    if not 0<=token<vocab:
        raise ValueError("wrong token")
    offset = 120+4*width*rank
    row = struct.unpack_from("<"+str(rank)+"f",blob,offset+token*rank*4)
    if row.count(1.)!=1 or row.count(0.)!=rank-1:
        raise ValueError("expected a positive projection")
    r = row.index(1.)
    if any(i%rank==r and i//rank!=token and v!=0
           for i,(v,) in enumerate(struct.iter_unpack("<f",blob[offset:-trailer]))):
        raise ValueError("shared projection")
    start = 120+4*width*r
    if factor==0:
        blob[start:start+4*width] = bytes(4*width)
        recipe = b"diagnostic-only/zero-token/"
    else:
        values = struct.unpack_from(f"<{width}f",blob,start)
        struct.pack_into(f"<{width}f",blob,start,*(v*factor for v in values))
        recipe = b"diagnostic-only/rescale-token/"+struct.pack("<f",factor)
    blob[56:88] = hashlib.sha256(recipe+struct.pack("<I",token)+bytes.fromhex(digest)).digest()
    blob[-32:] = hashlib.sha256(blob[:-32]).digest()
    return blob


def run(signed,out,model,build):
    if read(out,"results")["passed"]:
        raise ValueError("expected a rejected candidate")
    token, = exp.encode(build,model," (")
    blob = disable(out/"guarded.slie",read(out,"guarded-fit")["adapter_id"],token)
    bank = read(signed,"protocol")["training"]
    repairs = [trial.CASES[n] for group in bank.values() for n in group]
    lost = sorted({n for r in read(out,"results")["summary"].values() for n in r["losses"]})
    tasks = repairs+[trial.CASES[n] for n in lost]+trial.FRESH
    if len(set(t.name for t in tasks))!=len(tasks):
        raise ValueError("duplicate tasks")
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/"diagnostic.slie"
        file.write_bytes(blob)
        for b in trial.old.BACKENDS:
            with exp.Engine(model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
                rows,traces = trial.old.prior.measure(engine,engine._stage(file,blob[-32:].hex(),exp.BASE),tasks)
            original = {**read(out,b+"-history"),**read(out,b)["guarded"]}
            before = trial.old.correct({t.name:original[t.name] for t in tasks},tasks)
            after = trial.old.correct(rows,tasks,traces)
            report[b] = dict(wins=sorted(after-before),losses=sorted(before-after),
                             repairs=sum(t.name in after for t in repairs),rows=rows,traces=traces)
            print(b,report[b]["repairs"],"repairs",report[b]["wins"],report[b]["losses"],flush=True)
    exp.save(out/"ablation.json",dict(token=token,diagnostic_digest=blob[-32:].hex(),report=report))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("signed",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    run(**vars(parser.parse_args()))
