"""Loopback Metal comparison. Launch one server at a time, with identical text prompts."""
import asyncio
import json
import os
import socket
import statistics
import sys
import time

import aiohttp


async def measure(client, url, mode, rounds):
    samples = []
    for scenario, users, length, count, limit in [
        ("single", 1, 256, 1, 1), ("burst", 8, 128, 8, 1), ("rolling", 8, 128, 16, 16),
        ("branch", 8, 256, 8, 1)
    ]:
        for trial in range(rounds + 1):
            semaphore = asyncio.Semaphore(users)
            expected_hits = 128 if scenario == "branch" and mode in ("packed", "current") else 0

            async def request(i):
                async with semaphore:
                    n = length if scenario != "rolling" or i % 2 else 64
                    prompt = chr(65 + i) + " hello" * (n - 1)
                    if scenario == "branch":
                        prompt = " test" * 128 + chr(65+i) + " hello" * 127
                    body = dict(model="qwen", prompt=prompt, max_tokens=limit, temperature=0)
                    async with client.post(url+"/v1/completions", json=body) as response:
                        data = await response.json()
                        if response.status != 200:
                            raise RuntimeError(data)
                        usage = data["usage"]
                        if (usage["prompt_tokens"], usage["completion_tokens"]) != (n, limit):
                            raise ValueError((usage, data["choices"]))
                        if usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) != expected_hits:
                            raise ValueError((expected_hits, usage))
                        return n, data["choices"][0]["text"]
            start = time.perf_counter()
            replies = await asyncio.gather(*(request(i) for i in range(count)))
            elapsed = time.perf_counter() - start
            if trial:
                row = dict(mode=mode, scenario=scenario, seconds=elapsed, prompts=sum(n for n,_ in replies),
                           generated=count*limit, texts=[s for _,s in replies])
                samples.append(row)
                print(json.dumps(row), flush=True)
        print(mode, scenario, statistics.median(s["seconds"] for s in samples if s["scenario"]==scenario),
              file=sys.stderr, flush=True)


async def main(mode, model, rounds):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    url = "http://127.0.0.1:"+port
    env = dict(os.environ, SLIE_THREADS="4", PYTHONPATH="python")
    if mode == "llama":
        cmd = [os.environ["LLAMA_SERVER"], "-m", model, "--alias", "qwen", "-ngl", "99",
               "-ctk", "f32", "-ctv", "f32", "-fa", "off", "-c", "4096", "-np", "8",
               "-t", "4", "-tb", "4", "--no-cache-prompt", "-cram", "0"]
    else:
        # "default" is the saved pre-change library, "current" uses new defaults.
        cmd = [sys.executable, "-m", "slie_cpp.server", model, "--backend", "metal",
               "--slots", "4096", "--concurrency", "8", "--kv-format", "fp32", "--public-prefix", " test"*192]
        if mode == "packed":
            cmd.extend(["--metal-prefill-pages", "4", "--metal-join-pages"])
        elif mode not in ("default", "current"):
            raise ValueError(mode)
    process = await asyncio.create_subprocess_exec(*cmd, "--port", port, env=env, stdout=sys.stderr)
    try:
        async with aiohttp.ClientSession() as client:
            for _ in range(600):
                if process.returncode is not None:
                    raise RuntimeError("startup failed")
                try:
                    async with client.get(url+"/v1/models") as response:
                        if response.status == 200:
                            break
                except aiohttp.ClientError:
                    pass
                await asyncio.sleep(.1)
            else:
                raise TimeoutError("server startup")
            await measure(client, url, mode, int(rounds))
    finally:
        if process.returncode is None:
            process.terminate()
        await process.wait()


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
