"""CUPTI activity timing of SLIE's native CUDA kernels via PyTorch Kineto."""

import argparse
import collections
import json
from pathlib import Path

import torch
from slie_cpp import Engine


def trace(engine, steps, expected):
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        emitted = 0
        for _ in range(steps):
            emitted += len(engine.tick())
        if emitted != expected:
            raise RuntimeError(f"unexpected prefill width or EOS, got {emitted} tokens")
        torch.cuda.synchronize()
    times = collections.defaultdict(list)
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            name = e.name.split("(")[0].split("::")[-1]
            times[name].append(e.device_time_total / steps)
    total = sum(map(sum, times.values()))
    if total <= 0 or not any("attention" in k or "flash_gqa" in k for k in times):
        raise RuntimeError(f"missing CUDA kernel events {list(times)[:20]}")
    return {
        k: {"calls": len(t) / steps, "us": sum(t), "percent": sum(t) * 100 / total}
        for k, t in sorted(times.items(), key=lambda item: -sum(item[1]))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("prompts", type=Path)
    parser.add_argument("--width", type=int, choices=[128, 512, 1024], default=128)
    parser.add_argument(
        "--length", type=int, choices=[512, 2048, 4096, 8192], default=512
    )
    parser.add_argument("--kv-format", choices=["fp32", "fp16", "bf16"], default="fp32")
    args = parser.parse_args()
    if args.length < args.width:
        parser.error("profile length must be at least one group")
    prompt = next(
        row["text"]
        for row in json.loads(args.prompts.read_text())
        if row["n"] == args.length
    )
    torch.cuda.init()
    with Engine(
        args.model,
        backend="cuda",
        kv_format=args.kv_format,
        slots=max(4096, args.length + 512),
        concurrency=4,
    ) as engine:
        for _ in range(2):
            engine.submit(prompt, 17)
            for i in range(args.length // args.width + 16):
                engine.tick()
        engine.submit(prompt, 17)
        prefill = trace(engine, args.length // args.width, 1)
        decode = trace(engine, 16, 16)
        print(
            json.dumps({f"prefill_{args.width}": prefill, "decode": decode}, indent=2)
        )
