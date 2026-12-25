"""Counterbalance cache-format order within one local single-sequence benchmark."""
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

FORMATS = ("fp32","bf16","fp8_e4m3fn")
BACKENDS = ("--metal","--q8")
PROMPT,DECODE = 256,32


def inputs(binary,model):
    files = [binary,model,Path(__file__),Path("benchmarks/cpu.cpp")]
    result = {}
    for path in files:
        with path.open("rb") as f:
            result[str(path)] = hashlib.file_digest(f,"sha256").hexdigest()
    return result


def order():
    for i in range(len(FORMATS)):
        for backend in BACKENDS[::1 if i%2==0 else -1]:
            for fmt in FORMATS[i:]+FORMATS[:i]:
                yield i,backend,fmt


def parse(text):
    records = list(csv.DictReader(io.StringIO(text)))
    if len(records)!=1:
        raise ValueError("expected one measured run after warmup")
    row, = records
    if (int(row["run"]),int(row["prompt_tokens"]),int(row["decode_tokens"]))!=(1,PROMPT,DECODE):
        raise ValueError("benchmark dimensions")
    for key,n in (("prompt",PROMPT),("decode",DECODE)):
        ms,tps = float(row[key+"_ms"]),float(row[key+"_tps"])
        if not (ms>0 and tps>0 and math.isclose(ms*tps,n*1000,rel_tol=2e-5)):
            raise ValueError("inconsistent duration and rate")
    return row


def benchmark(mode,path,binary,model):
    meta = dict(inputs=inputs(binary,model),threads=4,prompt=PROMPT,decode=DECODE)
    if mode=="run":
        path.mkdir(mode=0o700)
        with (path/"plan.json").open("x") as f:
            json.dump(meta,f)
    if json.loads((path/"plan.json").read_text())!=meta:
        raise ValueError("input change")
    totals = {}
    for i,backend,fmt in order():
        dest = path/f"{i}{backend}-{fmt}.csv"
        if mode=="run":
            command = [binary,model,str(PROMPT),str(DECODE),"1",backend,fmt]
            output = subprocess.check_output(command,env=dict(os.environ,SLIE_THREADS="4"),timeout=180,text=True)
            with dest.open("x") as f:
                f.write(output)
        row = parse(dest.read_text())
        totals.setdefault((backend,fmt),[]).append([float(row[k+"_tps"]) for k in ("prompt","decode")])
    for (backend,fmt),times in totals.items():
        print(backend,fmt,*[(round(median(v),2),round(min(v),2),round(max(v),2)) for v in zip(*times)])


if __name__=="__main__":
    mode,folder,binary,model = sys.argv[1:]
    if mode not in ("run","audit"):
        raise ValueError("mode")
    benchmark(mode,Path(folder),Path(binary),Path(model))
