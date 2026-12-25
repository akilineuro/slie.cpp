"""ABBA profile of two local Metal libraries on the same scheduled HTTP traffic."""
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import rollout_connections as c
from rollout_connections import h,p,chat,check,LENGTH

ORDER=(0,1,1,0)
RATE=16
TOTAL=192
LIMIT=24


async def run(out,paths):
    public,tasks=chat.prompts(LENGTH)
    slots=LENGTH+chat.N*64
    with ExitStack() as stack:
        engines=[]
        reference=None
        for lib in paths:
            with patch.dict(os.environ,SLIE_LIBRARY=str(lib.resolve())):
                e=stack.enter_context(p.Engine(p.MODEL,backend="metal",public_prefix=public,public_prefix_special=True,
                    slots=slots,kv_bytes=slots*p.FORMATS["fp32"],kv_format="fp32",concurrency=chat.N))
            check(Path(e._lib._name).samefile(lib),"wrong native build")
            ref=h.reference(e,tasks,LENGTH)
            check(reference is None or reference==ref,"reference drift")
            reference=ref
            engines.append(e)
        (out/"reference.json").write_text(json.dumps(reference))
        for i,arm in enumerate(ORDER):
            engine=engines[arm]
            records={}
            samples=[]
            native=engine.tick
            def observed():
                before=engine.metal_profile(True)
                batch=native()
                after=engine.metal_profile(True)
                samples.append([*(b-a for a,b in zip(before,after,strict=True)),
                                sum(e.generated==1 for e in batch),len(batch)])
                return batch
            try:
                with (TemporaryDirectory() as tmp, patch.object(engine,"tick",observed),
                      patch.object(h,"RATE",RATE),patch.object(h,"TOTAL",TOTAL),
                      patch.object(h,"ClientSession",c.client(LIMIT,records))):
                    data=await h.measure(engine,ref,public,tasks,"update",Path(tmp))
            finally:
                engine.metal_profile(False)
            data.update(build=arm,connections=records,samples=samples)
            (out/f"{i}.json").write_text(json.dumps(data,allow_nan=False))
            print(i,arm,data["actions"],len(samples),flush=True)


def main(mode,out,*paths):
    check(len(paths)==2 and p.digest(paths[0])!=p.digest(paths[1]),"need different builds")
    spec=dict(order=ORDER,rate=RATE,total=TOTAL,limit=LIMIT,libs=list(map(str,paths)),
              hashes={str(v):p.digest(v) for v in (p.MODEL,*paths,"build/slie","build/slie-fit",
                  __file__,c.__file__,h.__file__,p.__file__,chat.__file__,Path(__file__).with_name("rollout_paced.py"),
                  "python/slie_cpp/server.py","python/slie_cpp/deployment.py","python/slie_cpp/__init__.py")})
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(spec))
        asyncio.run(run(out,paths))
    elif mode=="audit":
        from audit_mixed_final_http import audit
        check(json.loads((out/"plan.json").read_text())==json.loads(json.dumps(spec)),"different inputs")
        ref=json.loads((out/"reference.json").read_text())
        for i,arm in enumerate(ORDER):
            record=json.loads((out/f"{i}.json").read_text())
            check(record["build"]==arm,"wrong build")
            print(i,arm,audit(ref,record),flush=True)
    else:
        raise ValueError("mode")


if __name__=="__main__":
    main(sys.argv[1],*map(Path,sys.argv[2:]))
