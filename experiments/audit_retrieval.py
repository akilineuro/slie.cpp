"""Validate synthetic retrieval fixtures, outputs and recorded shared-page accounting."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

if __package__:
    from .metal_retrieval import BANDS, COUNT, FORMATS, LENGTHS, NAMES, fixtures, make_prefix, queries, score
else:
    from metal_retrieval import BANDS, COUNT, FORMATS, LENGTHS, NAMES, fixtures, make_prefix, queries, score


def validate(row,length,fmt):
    n = len(NAMES)
    slots = length+64*n
    per_slot = FORMATS[fmt]
    stats = row["burst"]
    if (row["length"]!=length or row["kv_format"]!=fmt or row["arena_bytes"]!=slots*per_slot
            or stats["capacity"]!=slots or stats["bytes_per_token"]!=per_slot
            or stats["reserved"]!=length or stats["resident"]!=length
            or stats["queued"] or stats["active"] or stats["hits"]!=n*length
            or stats["peak_active"]!=n or stats["batches"]!=COUNT
            or row["first_tick_resident"]!=slots):
        raise ValueError("invalid cache accounting")
    ticks = row["ticks_ms"]
    if (len(ticks)!=COUNT or sorted(ticks)!=ticks
            or any(not math.isfinite(v) or v<=0 for v in [*ticks,row["submit_ms"],row["setup_seconds"]])):
        raise ValueError("invalid timing")
    measured = score(row["outputs_hex"])
    if measured!=row["correct"]:
        raise ValueError("invalid answer counts")
    return [measured[b] for b in BANDS]


def audit(directory,model,cli):
    protocol = json.loads((directory/"protocol.json").read_text())
    with model.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    if (protocol["model_sha256"]!=digest or protocol["keys"]!=list(map(list,fixtures()))
            or protocol["formats"]!=list(FORMATS) or protocol["lengths"]!=list(LENGTHS)
            or protocol["max_tokens"]!=COUNT or protocol["criterion"]!="exact three-byte match"):
        raise ValueError("requires full protocol and matching checkpoint")
    def encode(text):
        return list(map(int,subprocess.check_output([cli,"tokenize",model,text],timeout=60).split()))
    for length in LENGTHS:
        text,starts = make_prefix(length,encode)
        if protocol["prefixes"][str(length)]!=dict(offsets=starts,sha256=hashlib.sha256(text.encode()).hexdigest()):
            raise ValueError("changed fixture")
        ids = encode(text)
        for start,(name,_) in zip(starts,fixtures()[::8]):
            if encode(text[:text.index(name+" = ")])!=ids[:start]:
                raise ValueError("incorrect target depth")
        suffixes = []
        for query,(_,gold) in zip(queries(text),fixtures()):
            prompt = encode(query)
            completed = encode(query+gold)
            if (prompt[:length]!=ids or len(prompt)+COUNT>32768 or completed[:-COUNT]!=prompt
                    or not 0<len(prompt)-length<=64-COUNT):
                raise ValueError("target boundary mismatch")
            suffixes.append(len(prompt)-length)
        for fmt in FORMATS:
            row = json.loads((directory/f"{length}-{fmt}.json").read_text())
            hits = validate(row,length,fmt)
            if row["burst"]["processed"]!=sum(suffixes)+(COUNT-1)*len(suffixes):
                raise ValueError("unexpected private computation")
            print(length,fmt,*hits,sum(hits),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--cli",type=Path,default=Path("build/slie"))
    args = parser.parse_args()
    audit(args.directory,args.model,args.cli)
