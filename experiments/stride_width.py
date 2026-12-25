"""Screen active width and FIFO capacity with one fixed surge and fit per process."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import subprocess
import sys
from unittest.mock import patch

import audit_stride_cycles as audit
from audit_stride_cycles import trial,check,r

GRID = ((16,16),(8,8),(24,16),(16,8),(8,16),(24,8))
BASE = Path("runs/stride-cycles-01")


@contextmanager
def settings(width,cap,cycles=1):
    check(width in (8,16,24) and cap in (8,16) and cycles in (1,3),"invalid profile")
    # The original driver pins its code hash for previous runs. Change only its
    # two width arguments in the isolated worker. Keep all 16 warmup prompts.
    engine,lines = r.c.Engine,trial.retries.first_lines
    def open_engine(*args,**kwargs):
        kwargs["concurrency"] = width
        return engine(*args,**kwargs)
    def iterator(*args,**kwargs):
        kwargs["width"] = width
        return lines(*args,**kwargs)
    with patch.object(trial,"CYCLES",cycles),patch.object(trial,"CAP",cap), \
         patch.object(r.c,"Engine",open_engine),patch.object(trial.retries,"first_lines",iterator):
        yield


def manifest(order,cycles):
    spec,body = trial.manifest()
    check(spec==r.read(BASE/"plan.json"),"baseline inputs changed")
    return dict(base=spec,cycles=cycles,profiles=list(map(list,order)),driver=r.t.digest(__file__),
                audit=r.t.digest(audit.__file__),criterion="maximize deliveries within 1s of scheduled arrival"),body


def score(root,order,cycles):
    plan,body = manifest(order,cycles)
    check(plan==r.read(root/"plan.json") and body==(root/"payload").read_bytes(),"input drift")
    for i,(width,cap) in enumerate(order):
        with settings(width,cap,cycles):
            out = root/str(i)
            row = audit.audit(out,True,width=width)
            peak = max(int(line.split()[1]) for line in (out/"samples").read_text().splitlines())
            check(peak==width and row["peak_depth"]==cap,"profile did not saturate")
            print(json.dumps(dict(index=i,width=width,cap=cap,**row)),flush=True)


def run(root,order,cycles):
    check(sys.platform=="darwin" and os.environ["SLIE_THREADS"]=="4","environment")
    if len(sys.argv)==4:
        index = int(sys.argv[3])
        out = root/str(index)
        out.mkdir(mode=0o700)
        with settings(*order[index],cycles):
            trial.measure(out,True,(root/"payload").read_bytes())
        return
    spec,body = manifest(order,cycles)
    root.mkdir(mode=0o700,exist_ok=False)
    trial.load.residual.save(root,"plan",spec)
    (root/"payload").write_bytes(body)
    for i,profile in enumerate(order):
        subprocess.run([sys.executable,sys.argv[0],"run",root,str(i)],check=True,timeout=420)
        print(profile,"complete",flush=True)


if __name__=="__main__":
    {"run":run,"audit":score}[sys.argv[1]](Path(sys.argv[2]),GRID,1)
