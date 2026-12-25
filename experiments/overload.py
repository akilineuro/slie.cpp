"""Paced streaming traffic, admission refusals and recovery on local HTTP."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import aiohttp
from aiohttp import web

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.arrival_load import request,peak_rss_bytes,provenance
from experiments.http_load import Engine,Deployment,PUBLIC
from slie_cpp.server import create_app,DISPATCH

PHASES = (("baseline",8,6),("pressure",40,40),("recovery",12,4))
BANK = 24


def offers():
    start = 0
    count = 0
    for phase,seconds,rate in PHASES:
        for i in range(seconds*rate):
            yield count,phase,start+i/rate,count%BANK
            count += 1
        start += seconds


def rss():
    return int(subprocess.check_output(["ps","-o","rss=","-p",str(os.getpid())]))*1024


def plan(model,library,limit):
    return dict(build=provenance(model,library),driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                concurrency=8,queue=limit,slots=4096,bank=BANK,phases=PHASES,backend="metal",
                mixed=True,first_ms=500,complete_ms=1000,release=False)


async def measure(engine,spec,out):
    app = create_app(Deployment(engine,"local"),limit=spec["concurrency"]+spec["queue"])
    runner = web.AppRunner(app,handler_cancellation=True,access_log=None)
    await runner.setup()
    try:
        site = web.TCPSite(runner,"127.0.0.1",0)
        await site.start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}"
        endpoint = url+"/v1/completions"
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                timeout=aiohttp.ClientTimeout(total=30)) as client:
            async def metrics():
                async with client.get(url+"/metrics") as r:
                    r.raise_for_status()
                    return await r.json()
            refs = [await request(client,endpoint,i,time.monotonic(),mixed=True) for i in range(BANK)]
            if any(r["status"]!=200 for r in refs):
                raise RuntimeError("warmup failed")
            (out/"reference.json").write_text(json.dumps(refs))
            before = await metrics()
            (out/"before.json").write_text(json.dumps(before))
            start = time.monotonic()+.15
            async def send(index,phase,offset,task):
                due = start+offset
                row = await request(client,endpoint,task,due,mixed=True)
                return dict(row,index=index,phase=phase,offset=offset)
            async def monitor():
                with (out/"samples.jsonl").open("x") as f:
                    for i in range(121):
                        due = start+i/2
                        await asyncio.sleep(max(0,due-time.monotonic()))
                        sample = await metrics()
                        sample["jobs"] = len(app[DISPATCH].jobs)
                        sample["at"] = time.monotonic()-start
                        if i%4==0:
                            sample["rss"] = await asyncio.to_thread(rss)
                        print(json.dumps(sample),file=f,flush=True)
            sampler = asyncio.create_task(monitor())
            jobs = []
            for item in offers():
                await asyncio.sleep(max(0,start+item[2]-time.monotonic()))
                jobs.append(asyncio.create_task(send(*item)))
            rows = await asyncio.gather(*jobs)
            await sampler
            for _ in range(100):
                after = await metrics()
                if not app[DISPATCH].jobs and not (after["active"] or after["queued"]):
                    break
                await asyncio.sleep(.01)
            (out/"rows.json").write_text(json.dumps(rows))
            (out/"after.json").write_text(json.dumps(after))
            print("offered",len(rows),"refused",after["rejected"],flush=True)
    finally:
        await runner.cleanup()


def run(model,out,queue):
    out.mkdir(mode=0o700,exist_ok=False)
    with Engine(model,backend="metal",q8=False,public_prefix=PUBLIC,slots=4096,
                concurrency=8,queue_limit=queue) as engine:
        spec = plan(model,engine._lib._name,queue)
        (out/"plan.json").write_text(json.dumps(spec,indent=2))
        asyncio.run(measure(engine,spec,out))
        (out/"peak.json").write_text(json.dumps(peak_rss_bytes()))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
