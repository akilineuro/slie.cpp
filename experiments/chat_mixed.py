"""Paced loopback chat with independently checked range outputs and partial KV reuse."""
import argparse
import asyncio
import json
import math
from pathlib import Path
import sys
import time

import aiohttp
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine
from slie_cpp.server import create_app, chat_prompt

SYSTEM = ("You are a Python interpreter. Return only the exact output of the given expression "
          "as a Python list of integers. Do not explain. Do not use Markdown. Example: given "
          "list(range(2, 6)), respond with [2, 3, 4, 5]. List every integer.")
CASES = 16


def payload(case, hit):
    system = SYSTEM if hit else SYSTEM.replace("You are", "Act as")
    question = f"list(range({case}, {case+8}))"
    return dict(model="qwen", messages=[dict(role="system",content=system),
                dict(role="user",content=question)], stream=True, temperature=0,
                max_tokens=40, stream_options=dict(include_usage=True))


def correct(case, text, length=8):
    # Parse only a list of integers. Never execute a response.
    try:
        values = json.loads(text)
    except (ValueError, RecursionError):
        return False
    return (type(values) is list and all(type(v) is int for v in values)
            and values == list(range(case,case+length)))


def workload(count):
    # Rotate misses so both prompts for every case occur once per 64 requests.
    return [(i%CASES, (i+i//CASES)%4 != 3) for i in range(count)]


async def stream(session, url, case, hit, due):
    await asyncio.sleep(max(0, due-time.perf_counter()))
    launch = time.perf_counter()
    times, pieces = [], []
    finish = usage = None
    async with session.post(url,json=payload(case,hit)) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            packet = json.loads(line[6:])
            if packet.get("usage"):
                usage = packet["usage"]
            for choice in packet["choices"]:
                piece = choice["delta"].get("content","")
                if piece:
                    times.append(time.perf_counter())
                    pieces.append(piece)
                if choice["finish_reason"]:
                    finish = choice["finish_reason"]
        else:
            raise RuntimeError("missing terminator")
    end = time.perf_counter()
    if (not times or finish not in ("stop","length") or not usage or
            usage["prompt_tokens_details"]["cached_tokens"] != (64 if hit else 0)
            or not 1 <= usage["completion_tokens"] <= 40
            or usage["total_tokens"] != usage["prompt_tokens"]+usage["completion_tokens"]):
        raise RuntimeError("missing output, bad accounting or wrong cache route")
    text = "".join(pieces)
    return dict(case=case,hit=hit,text=text,correct=correct(case,text),finish=finish,
                tokens=usage["completion_tokens"],prompt=usage["prompt_tokens"],
                first=times[0]-due,done=end-due,lag=launch-due,
                gap=max((b-a for a,b in zip(times,times[1:])),default=0))


def summarize(rows):
    def p95(key):
        return sorted(r[key] for r in rows)[math.ceil(len(rows)*.95)-1]
    return dict(count=len(rows),correct=sum(r["correct"] for r in rows),
                changed=sum(r["changed"] for r in rows),
                gained=sum(r["gain"] for r in rows),lost=sum(r["loss"] for r in rows),
                tokens=sum(r["tokens"] for r in rows),
                **{k+"_p95":p95(k) for k in ("first","done","gap","lag")})


async def measure(engine,session,url,plan,rate,group,reference):
    initial = engine.stats()
    start = time.perf_counter()
    rows = await asyncio.gather(*(stream(session,url,case,hit,start+(i//group)*group/rate)
                                  for i,(case,hit) in enumerate(plan)))
    elapsed = time.perf_counter()-start
    stats = engine.stats()
    if (stats["reserved"]!=64 or stats["resident"]!=64 or stats["active"] or stats["queued"]
            or stats["pending_prefill"] or stats["hits"]-initial["hits"]!=64*sum(r["hit"] for r in rows)):
        raise RuntimeError(f"leaked jobs or inconsistent cache hits {stats}")
    for row in rows:
        ref = reference[row["case"],row["hit"]]
        row.update(changed=any(row[k]!=ref[k] for k in ("text","finish","tokens","prompt")),
                   gain=row["correct"] and not ref["correct"],loss=ref["correct"] and not row["correct"])
    return dict(elapsed=elapsed, responses_s=len(rows)/elapsed, stats=summarize(rows),
                hits=summarize([r for r in rows if r["hit"]]),
                misses=summarize([r for r in rows if not r["hit"]]),
                windows=[summarize(rows[i:i+32]) for i in range(0,len(rows),32)],rows=rows)


async def main(args):
    prefix = chat_prompt([dict(role="system",content=SYSTEM)],generation=False)
    plan = workload(args.requests)
    with Engine(args.model,backend="metal",slots=4096,kv_format="bf16",concurrency=8,
                public_prefix=prefix,public_prefix_special=True,queue_limit=len(plan)) as engine:
        runner = web.AppRunner(create_app(engine,limit=len(plan)+8),access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner,"127.0.0.1",0).start()
            url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/chat/completions"
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=128)) as session:
                reference = {}
                for hit in (True,False):
                    for case in range(CASES):
                        reference[case,hit] = await stream(session,url,case,hit,time.perf_counter())
                print(json.dumps(dict(reference=list(reference.values()),rate=args.rate,
                                      group=args.group,requests=args.requests)),flush=True)
                for flag in (False,True,True,False):
                    engine.set_metal_tiled_prompts(flag)
                    report = await measure(engine,session,url,plan,args.rate,args.group,reference)
                    print(json.dumps(dict(tiled=flag,**report),allow_nan=False),flush=True)
        finally:
            await runner.cleanup()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/qwen.gguf")
    parser.add_argument("--requests",type=int,default=192)
    parser.add_argument("--rate",type=float,default=8)
    parser.add_argument("--group",type=int,default=4)
    args = parser.parse_args()
    if (args.requests<64 or args.requests%64 or not math.isfinite(args.rate) or args.rate<=0
            or not 1<=args.group<=args.requests or args.requests%args.group):
        parser.error("use a positive rate, whole 64-request cycles and equal groups")
    asyncio.run(main(args))
