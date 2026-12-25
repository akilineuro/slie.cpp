"""Local digest lookup cost and paired HTTP bursts on a shared public prefix."""
import asyncio
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

from aiohttp.test_utils import TestClient, TestServer
from multidict import CIMultiDict

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine
from slie_cpp.access import BearerAccess,LiveBearerAccess,Principal,issue
from slie_cpp.server import create_app


def lookup(n):
    # Synthetic digests are local benchmark fixtures, never deployed credentials.
    token,record=issue(Principal("main","user"))
    records=[dict(record,sha256=hashlib.sha256(str(i).encode()).hexdigest(),user=str(i)) for i in range(n-1)]
    auth=BearerAccess(records+[record])
    headers=CIMultiDict(Authorization="Bearer "+token)
    samples=[]
    for _ in range(7):
        start=time.perf_counter_ns()
        for _ in range(20000):
            auth.resolve(headers)
        samples.append((time.perf_counter_ns()-start)/20000)
    return statistics.median(samples)


async def burst(engine,access,keys):
    app=create_app(engine,access=access,tenant_limit=8 if access else None)
    async with TestClient(TestServer(app)) as client:
        async def request(i):
            headers={"Authorization":"Bearer "+keys[i]}
            body=dict(prompt=" hello"*64+f"\n# key {i}\ndef value():\n    return",model="qwen",max_tokens=8)
            async with client.post("/v1/completions",headers=headers,json=body) as response:
                assert response.status==200
                data=await response.json()
                assert data['usage']['prompt_tokens_details']['cached_tokens']==64
                return data['choices'][0]['text']
        async def wave():
            return await asyncio.gather(*(request(i) for i in range(len(keys))))
        expected=await wave()
        start=time.perf_counter()
        actual=await wave()
        duration=time.perf_counter()-start
        assert expected==actual
        return round(duration*1000,2),actual


async def measure(model, *, live=False):
    pairs=[issue(Principal(str(i%4),str(i))) for i in range(24)]
    keys,records=zip(*pairs)
    access=BearerAccess(list(records))
    policies = [None, access]
    labels = ["off", "on"]
    if live:
        policies = [access, LiveBearerAccess(list(records))]
        labels = ["static", "live"]
    result=dict(resolve_ns={n:lookup(n) for n in (1,1000,100000)},bursts_ms=[])
    with Engine(model,backend="metal",slots=2048,kv_format="int4",
                concurrency=24,public_prefix=" hello"*64) as engine:
        reference=None
        for enabled in (False,True,True,False,True,False,False,True):
            duration,actual=await burst(engine,policies[enabled],keys)
            if live:
                assert not policies[1]._requests
            if reference is None:
                reference=actual
            assert reference==actual
            result["bursts_ms"].append(dict(auth=labels[enabled] if live else enabled,ms=duration))
    result["median_ms"]={k:statistics.median(s["ms"] for s in result["bursts_ms"] if s["auth"]==v)
                         for k,v in zip(labels,labels if live else [False,True])}
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--live", action="store_true", help="compare static and live authorization")
    args = parser.parse_args()
    asyncio.run(measure(args.model, live=args.live))
