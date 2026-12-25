"""Start the real CLI with spare native capacity and a one-job HTTP limit."""
import asyncio
import os
from pathlib import Path
import re
import sys

import aiohttp


async def main():
    python = str(Path(__file__).resolve().parents[1]/"python")
    server = await asyncio.create_subprocess_exec(
        sys.executable, "-u", "-m", "slie_cpp.server", sys.argv[1], "--port", "0",
        "--concurrency", "4", "--queue", "4", "--http-limit", "1", "--slots", "512",
        env=dict(os.environ, PYTHONPATH=python), stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT)
    try:
        logs = []
        while True:
            line = await asyncio.wait_for(server.stdout.readline(), 30)
            assert line, logs
            logs.append(line)
            match = re.search(rb"http://127\.0\.0\.1:[0-9]+", line)
            if match:
                break
        base = match.group().decode()
        url = base + "/v1/completions"
        body = dict(model="qwen", prompt="1, 2, 3, 4, 5,", max_tokens=1)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
            async with session.post(url, json=dict(body, stream=True, max_tokens=32)) as first:
                assert first.status == 200
                async with session.post(url, json=body) as overflow:
                    assert overflow.status == 429
                    assert (await overflow.json())["error"]["type"] == "rate_limit_error"
                assert (await first.read()).rstrip().endswith(b"data: [DONE]")
            async with session.post(url, json=body) as recovered:
                assert recovered.status == 200
                assert (await recovered.json())["usage"]["completion_tokens"] == 1
            async with session.get(base + "/metrics") as response:
                stats = await response.json()
                assert stats["rejected"] == stats["rejected_dispatch"] == 1
                assert stats["accepted"] == 2 and stats["healthy"]
                assert stats["active"] == stats["queued"] == stats["cancelled"] == 0
    finally:
        if server.returncode is None:
            server.terminate()
        try:
            await asyncio.wait_for(server.wait(), 10)
        except asyncio.TimeoutError:
            server.kill()
            await server.wait()
            raise


asyncio.run(main())
