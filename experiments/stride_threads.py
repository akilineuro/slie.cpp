"""Matched CPU thread limits for the training subprocess only."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns
from unittest.mock import patch

import stride_load as trial
from stride_load import residual as worker,check,r
from audit_stride_load import samples,timings

ORDER = (1,2,2,1)


def manifest():
    base,body = trial.spec()
    return dict(base=base,driver=r.t.digest(__file__),threads=list(ORDER)),body


def fit(threads,out,seed,body):
    start = monotonic_ns()
    result = subprocess.check_output([worker.f.FIT,r.MODEL,out/f"{seed}.slie","--seed",str(seed),
            *worker.h.r.FLAGS,"--parent",worker.OLD/f"{seed}-1.slie"],input=body,timeout=600,
            env=dict(os.environ,SLIE_THREADS=str(threads)))
    return dict(start=start,end=monotonic_ns(),threads=threads,
                info=dict(line.split("\t") for line in result.decode().splitlines()))


def run(root):
    check(os.environ["SLIE_THREADS"]=="4" and sys.platform=="darwin","environment")
    if len(sys.argv)==3:
        i = int(sys.argv[2])
        out = root/str(i)
        out.mkdir(mode=0o700)
        with patch.object(worker,"train",lambda *args:fit(ORDER[i],*args)):
            trial.measure(out,True,(root/"payload").read_bytes())
        return
    spec,body = manifest()
    root.mkdir(mode=0o700,exist_ok=False)
    worker.save(root,"plan",spec)
    (root/"payload").write_bytes(body)
    for i,n in enumerate(ORDER):
        subprocess.run([sys.executable,__file__,root,str(i)],check=True,timeout=240)
        print(i,n,"complete",flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
