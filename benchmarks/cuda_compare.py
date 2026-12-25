"""Loopback streaming comparison. Generate prompts once with the pinned SLIE tokenizer."""

import argparse
import asyncio
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

import aiohttp

SHAPES = ((128, 1), (512, 1), (2048, 1), (128, 4), (512, 4))
LONG_SHAPES = ((2048, 4), (4096, 4), (8192, 4))
OUTPUT = 32


def make_prompts(cli, model, rounds):
    def counts(lines):
        raw = subprocess.check_output(
            [cli, "tokenize-batch", model],
            input="".join(line.encode().hex() + "\n" for line in lines).encode(),
        )
        return [len(row.split()) for row in raw.splitlines()]

    prompts = []
    suffix = "\n    1000, 1001, 1002, 1003, 1004, 1005,"
    for length, clients in SHAPES:
        for r in range(rounds + 1):
            for user in range(clients):
                serial = len(prompts)
                prefix = chr(65 + serial % 26) + str(serial) + " = [\n"
                prompts.append(
                    {"n": length, "c": clients, "r": r, "user": user, "text": prefix}
                )
    lengths = counts([row["text"] + " 123," + suffix for row in prompts])
    for row, used in zip(prompts, lengths, strict=True):
        # Qwen splits decimal digits. Five consecutive lengths can all be
        # represented by a pair of comma-terminated numbers.
        repeat, extra = divmod(row["n"] - used - 6, 5)
        row["text"] += (
            " 123," * (repeat + 1) + " " + "7" * (extra + 1) + ", 0," + suffix
        )
    if counts([r["text"] for r in prompts]) != [r["n"] for r in prompts]:
        raise ValueError("token length mismatch")
    return prompts


async def request(session, url, row):
    payload = {
        "model": "qwen",
        "prompt": row["text"],
        "max_tokens": OUTPUT,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    chunks = []
    usage = None
    finish = None
    done = False
    async with session.post(url, json=payload) as response:
        if response.status != 200:
            raise RuntimeError((response.status, (await response.text())[:500]))
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                if choice.get("text"):
                    chunks.append((time.perf_counter(), choice["text"]))
    end = time.perf_counter()
    if (
        not done
        or not chunks
        or not usage
        or usage["prompt_tokens"] != row["n"]
        or usage["completion_tokens"] != OUTPUT
    ):
        raise RuntimeError((done, usage, finish, len(chunks), row["n"], chunks[:2]))
    output = "".join(x[1] for x in chunks)
    return {
        "ttft_ms": 1000 * (chunks[0][0] - start),
        "elapsed_ms": 1000 * (end - start),
        "tokens": usage["completion_tokens"],
        "events": len(chunks),
        "usage": usage,
        "finish": finish,
        "output": output,
    }


async def bench(args):
    data = args.prompts.read_bytes()
    rows = json.loads(data)
    print("prompt_sha256", hashlib.sha256(data).hexdigest(), flush=True)
    url = f"http://127.0.0.1:{args.port}/v1/completions"
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=240)
    ) as session:
        async with session.get(f"http://127.0.0.1:{args.port}/v1/models") as response:
            response.raise_for_status()
            models = (await response.json())["data"]
            if not any(
                m["id"] == "qwen" and m.get("owned_by") == args.owner for m in models
            ):
                raise ValueError(f"unexpected server identity: {models}")
            print("model_owner", args.owner, flush=True)
        for n, c in SHAPES:
            results = []
            for r in range(args.rounds + 1):
                batch = [x for x in rows if (x["n"], x["c"], x["r"]) == (n, c, r)]
                if len(batch) != c:
                    raise ValueError("missing prompts")
                start = time.perf_counter()
                requests = await asyncio.gather(
                    *(request(session, url, row) for row in batch)
                )
                duration = time.perf_counter() - start
                result = {
                    "engine": args.engine,
                    "n": n,
                    "c": c,
                    "r": r,
                    "wall_s": duration,
                    "output_tps": OUTPUT * c / duration,
                    "requests": requests,
                }
                with args.output.open("a") as f:
                    print(json.dumps(result), file=f)
                if r:
                    results.append(result)
            reqs = [q for result in results for q in result["requests"]]
            first = statistics.median(q["ttft_ms"] for q in reqs)
            decode = statistics.median(
                (OUTPUT - 1) * 1000 / (q["elapsed_ms"] - q["ttft_ms"]) for q in reqs
            )
            throughput = statistics.median(x["output_tps"] for x in results)
            print(
                args.engine,
                n,
                c,
                round(first, 2),
                round(decode, 2),
                round(throughput, 2),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine")
    parser.add_argument(
        "--long", action="store_true", help="four streams at 2K, 4K and 8K"
    )
    parser.add_argument("--prompts", type=Path, default=Path("prompts.json"))
    parser.add_argument(
        "--owner", help="Expected /v1/models owner, checked before timing"
    )
    parser.add_argument("--port", type=int, default=18291)
    parser.add_argument("--clients", type=int, help="simultaneous streams for --long")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cli", default="cuda/slie")
    parser.add_argument("--model", default="models/qwen.gguf")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.long:
        SHAPES = LONG_SHAPES
    if args.clients is not None:
        if not args.long or args.clients < 1:
            parser.error("--clients requires --long and a positive count")
        SHAPES = tuple((length, args.clients) for length, _ in LONG_SHAPES)
    if args.rounds < 1:
        parser.error("at least one timed round required")
    if args.engine == "generate":
        args.prompts.write_text(
            json.dumps(make_prompts(args.cli, args.model, args.rounds))
        )
    else:
        if not args.owner:
            parser.error("--owner required")
        if not args.output or args.output.exists():
            parser.error("new --output path required")
        asyncio.run(bench(args))
