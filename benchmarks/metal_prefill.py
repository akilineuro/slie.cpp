"""Compare two SLIE builds and llama.cpp on the same cold Qwen prompt IDs."""
from array import array
import argparse
import csv
import math
import os
from pathlib import Path
from statistics import median
import subprocess


def read_logits(path):
    scores = array("f", path.read_bytes())
    if not scores or not all(map(math.isfinite, scores)):
        raise ValueError(f"missing or invalid logits in {path}")
    return scores


def compare(args):
    if not args.report:
        args.output.mkdir(parents=True, exist_ok=False)
    if args.paired:
        lengths = (16384, 32768)
        order = ("llama", "old-fp32", "new-fp32", "llama-bf16", "old-bf16", "new-bf16")
    elif args.long:
        lengths = (16384, 32768)
        order = ("llama", "old", "fp16-fp32", "bf16-fp32", "fp16-bf16", "fp32-fp32")
    else:
        lengths = (1024, 4096, 8192)
        order = ("old", "new", "llama", "llama", "new", "old")
    trials = order + ("recheck-bf16", "recheck-fp32") if args.matmul else order
    for n in lengths:
        times = {name: [] for name in order}
        reference = None
        for i, trial in enumerate(trials, 1):
            repeat = trial.startswith("recheck-")
            name = trial.replace("recheck-", "new-")
            stem = f"{trial}-{n}" if args.long else f"bench-{n}-{name}-{i}"
            path = args.output / (stem + ".csv")
            log = args.output / (stem + ".log") if args.long else path.with_suffix(".csv.log")
            decode = 0 if args.long else 1
            llama = name in ("llama", "llama-bf16")
            runs = (2 if llama else 1) if args.long else 3
            if not args.report:
                if llama:
                    engine, precision = args.llama, "fp32"
                    flags = ["4", "--metal-flash-bf16" if name=="llama-bf16" else "--metal-flash"]
                elif args.paired:
                    version, cache = name.split("-")
                    engine = getattr(args, version)
                    precision = "fp16"
                    flags = ["--metal", cache]
                else:
                    precision, cache = name.split("-") if "-" in name else ("fp32", "fp32")
                    engine = args.old if name=="old" else args.new
                    flags = ["--metal", cache]
                cmd = [engine, args.model, str(n), str(decode), str(runs)]
                cmd += flags
                env = dict(os.environ, SLIE_METAL_FLASH="1" if args.long or name=="new" else "0",
                           SLIE_METAL_STAGES="0",
                           SLIE_METAL_TENSOR="1" if args.matmul or (args.tensor and name.startswith("new-")) else "0",
                           SLIE_METAL_MATMUL="1" if args.matmul and name.startswith("new-") else "0",
                           SLIE_METAL_Q5_128="1" if args.long and not args.paired and name not in ("old", "llama") else "0",
                           SLIE_METAL_COMPUTE=precision)
                env.pop("SLIE_BENCH_LOGITS", None)
                if args.long and not llama:
                    env["SLIE_BENCH_LOGITS"] = str(path.with_suffix(".bin"))
                with path.open("w") as stream, log.open("w") as errors:
                    subprocess.run(cmd, env=env, stdout=stream, stderr=errors, check=True)
            if llama:
                messages = log.read_text().splitlines()
                if not any("flash_attn" in line and "enabled" in line for line in messages):
                    raise RuntimeError("llama.cpp did not confirm Flash Attention")
                if name=="llama-bf16" and not any("flash_attn" in line and "bf16" in line for line in messages):
                    raise RuntimeError("llama.cpp did not confirm BF16 attention")
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            if len(rows)!=runs or any(int(r["prompt_tokens"])!=n or int(r["decode_tokens"])!=decode for r in rows):
                raise ValueError(f"unexpected trial count or workload in {path}")
            for row in rows:
                ms = float(row["prompt_ms"])
                if not math.isfinite(ms) or ms<=0:
                    raise ValueError(f"invalid prompt duration in {path}")
                times[name].append(ms)
            if args.long and not llama:
                scores = read_logits(path.with_suffix(".bin"))
                if repeat:
                    original = read_logits(args.output / f"{name}-{n}.bin")
                    if scores.tobytes()!=original.tobytes():
                        raise ValueError(f"non-repeatable final logits in {path}")
                    continue
                if name=="old" or name.startswith("old-"):
                    reference = scores
                if args.paired and not args.tensor and scores.tobytes()!=reference.tobytes():
                    raise ValueError(f"final logits changed in {path}")
                mse = sum((a-b)**2 for a,b in zip(scores,reference,strict=True))/len(scores)
                print(f"{n} {name} top {scores.index(max(scores))} logit RMS {math.sqrt(mse):.6f}")
        for name, samples in times.items():
            ms = median(samples)
            print(f"{n} {name} {ms:.2f} ms {1000*n/ms:.1f} prompt tok/s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--matmul", action="store_true", help="tensor attention on both builds, native tensor projections on the new build")
    modes.add_argument("--tensor", action="store_true", help="paired workloads with native tensor attention in the new engine, report logit drift")
    modes.add_argument("--paired", action="store_true", help="16K and 32K FP16, require exact old/new parity for FP32 and BF16 KV")
    modes.add_argument("--long", action="store_true", help="16K and 32K prefill only, compare mixed precision and KV storage")
    parser.add_argument("--report", action="store_true", help="validate and summarize existing CSV files")
    for key in ("old", "new", "llama", "model", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.tensor = args.tensor or args.matmul
    args.paired = args.paired or args.tensor
    args.long = args.long or args.paired
    compare(args)
