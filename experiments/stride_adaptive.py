"""Two passes in reverse order on a common Metal engine shape."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import subprocess
import sys
from unittest.mock import patch

from stride_width import BASE,trial,check,r
from slie_cpp import adaptive_retries as adaptive

FIRST = (8,10,"adaptive",12)
ORDER = FIRST+FIRST[::-1]
LIMITS = dict(minimum=8,maximum=12,service_ms=650,window=16)


def manifest():
    base,body = trial.manifest()
    check(base==r.read(BASE/"plan.json"),"prior inputs changed")
    return dict(order=list(ORDER),limits=LIMITS,queue=8,cycles=1,base=base,
                driver=r.t.digest(__file__),controller=r.t.digest(adaptive.__file__),
                criterion="gain timely correct and total correct over width 8 on both passes"),body


@contextmanager
def settings(profile,observations):
    check(profile in FIRST,"profile")
    engine,lines = r.c.Engine,trial.retries.first_lines
    def open_engine(*args,**kwargs):
        kwargs["concurrency"] = LIMITS["maximum"]
        return engine(*args,**kwargs)
    def iterator(engine,inbox,**kwargs):
        if not isinstance(inbox,trial.Inbox):
            kwargs["width"] = LIMITS["minimum"]
            return lines(engine,inbox,**kwargs)
        if profile=="adaptive":
            kwargs.pop("width")
            def observe(index,service,waiting,width):
                observations.append((trial.clock(),inbox.ids[index],service,waiting,width))
            return adaptive.adaptive_first_lines(engine,inbox,adaptive.AdaptiveWidth(**LIMITS),
                                                 observe=observe,**kwargs)
        kwargs["width"] = profile
        return lines(engine,inbox,**kwargs)
    with patch.object(trial,"CYCLES",1),patch.object(trial,"CAP",8), \
         patch.object(r.c,"Engine",open_engine),patch.object(trial.retries,"first_lines",iterator):
        yield


def run(root):
    check(sys.platform=="darwin" and os.environ["SLIE_THREADS"]=="4","environment")
    if len(sys.argv)==3:
        index = int(sys.argv[2])
        out = root/str(index)
        out.mkdir(mode=0o700)
        observations = []
        with settings(ORDER[index],observations):
            trial.measure(out,True,(root/"payload").read_bytes())
        trial.load.residual.save(out,"observations",observations)
        return
    spec,body = manifest()
    root.mkdir(mode=0o700,exist_ok=False)
    trial.load.residual.save(root,"plan",spec)
    (root/"payload").write_bytes(body)
    for i,profile in enumerate(ORDER):
        subprocess.run([sys.executable,__file__,root,str(i)],check=True,timeout=240)
        print(i,profile,"complete",flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
