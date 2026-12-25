"""Forced-ID comparison with aligned context, isolated child timings and paired logits."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(a, b):
    if (
        a.ndim != 1
        or a.shape != b.shape
        or not a.size
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("invalid logit captures")
    x, y = a.astype(float), b.astype(float)
    cosine = float((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)))
    if not math.isfinite(cosine):
        raise ValueError("invalid cosine")
    return {
        "rmse": float(np.sqrt(np.mean((x - y) ** 2))),
        "cosine": cosine,
        "top": [int(x.argmax()), int(y.argmax())],
        "exact": a.tobytes() == b.tobytes(),
    }


def validate_reference(log, mode, context):
    flash, layers = ("enabled", 25) if mode == "metal" else ("disabled", 0)
    if not (
        re.search(rf"flash_attn\s+= {flash}\b", log)
        and f"offloaded {layers}/25 layers" in log
        and re.search(rf"\(\s*{context} cells,.*K \(f32\).*V \(f32\)", log)
    ):
        raise RuntimeError("unverified reference settings")


def run(args):
    if args.reference_mapped_weights and args.llama:
        raise ValueError("reference mapping requires a SLIE reference and --no-llama")
    model = Path("models/qwen.gguf")
    source = digest(model)
    if source != "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32":
        raise ValueError("wrong model")
    paths = {"slie": args.slie, "reference": args.reference}
    hashes = {name: digest(path) for name, path in paths.items()}
    root = args.output
    root.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLIE_", "GGML_"))}
    env.update(
        SLIE_THREADS="4",
        SLIE_METAL_COMPUTE="fp16",
        SLIE_METAL_FLASH="1",
        SLIE_METAL_TENSOR="1",
        SLIE_METAL_MATMUL="1",
    )
    reports = []
    for item in args.cases:
        mode, p, n, runs = item.split(",")
        p, n, runs = map(int, (p, n, runs))
        if mode not in ("cpu", "metal") or p < 1 or n < 0 or p + n > 32768 or runs < 1:
            raise ValueError("invalid workload")
        context = ((p + n + 255) // 256) * 256
        env["SLIE_BENCH_CONTEXT"] = str(context)
        results = {k: [] for k in paths}
        stages = ["prompt"] + (["decode"] if n else [])
        captures = {}
        for repeat in range(args.passes):
            for name in list(paths) if repeat % 2 == 0 else list(reversed(paths)):
                env["SLIE_METAL_PREFILL_ROWS"] = str(
                    args.rows if name == "slie" else 256
                )
                mapped = args.mapped_weights if name == "slie" else args.reference_mapped_weights
                if mapped:
                    if mode != "metal":
                        raise ValueError("mapped weights require Metal")
                    env["SLIE_METAL_MAPPED_WEIGHTS"] = "1"
                    env["SLIE_METAL_MEMORY"] = "1"
                else:
                    env.pop("SLIE_METAL_MAPPED_WEIGHTS", None)
                    env.pop("SLIE_METAL_MEMORY", None)
                if args.tensor_gate_128 and name == "slie":
                    if mode != "metal":
                        raise ValueError("wide tensor gate requires Metal")
                    env["SLIE_METAL_TENSOR_GATE_128"] = "1"
                    env["SLIE_METAL_MEMORY"] = "1"
                else:
                    env.pop("SLIE_METAL_TENSOR_GATE_128", None)
                if args.odd_head and name == "slie":
                    if mode != "metal":
                        raise ValueError("odd-head attention requires Metal")
                    env["SLIE_METAL_ODD_HEAD"] = "1"
                else:
                    env.pop("SLIE_METAL_ODD_HEAD", None)
                if args.i8mm and name == "slie":
                    if mode != "cpu" or p < 8:
                        raise ValueError("I8MM requires a CPU prompt of at least eight tokens")
                    env["SLIE_CPU_I8MM"] = "1"
                else:
                    env.pop("SLIE_CPU_I8MM", None)
                base = root / f"{mode}-{p}-{n}-{repeat}-{name}"
                env["SLIE_BENCH_LOGITS"] = str(base) + ".prompt"
                env["SLIE_BENCH_DECODE_LOGITS"] = str(base) + ".decode"
                flags = ["--metal" if mode == "metal" else "--q8", "fp32"]
                if args.llama and name == "reference":
                    flags = ["4"] + (["--metal-flash"] if mode == "metal" else [])
                cmd = [
                    "/usr/bin/time",
                    "-l",
                    paths[name],
                    model,
                    str(p),
                    str(n),
                    str(runs),
                    *flags,
                ]
                with (
                    base.with_suffix(".csv").open("x") as out,
                    base.with_suffix(".log").open("x") as err,
                ):
                    subprocess.run(
                        cmd, stdout=out, stderr=err, env=env, check=True, timeout=360
                    )
                log = base.with_suffix(".log").read_text()
                if args.llama and name == "reference":
                    validate_reference(log, mode, context)
                if args.i8mm and name == "slie" and "SLIE CPU I8MM enabled" not in log:
                    raise RuntimeError("missing CPU I8MM confirmation")
                if args.tensor_gate_128 and name == "slie" and "SLIE tensor gate rows=128" not in log:
                    raise RuntimeError("missing wide tensor gate dispatch")
                if mapped and "SLIE memory mapped " not in log:
                    raise RuntimeError("missing mapped Metal confirmation")
                rss = int(re.search(r"(\d+)\s+maximum resident set size", log)[1])
                rows = list(
                    csv.DictReader(base.with_suffix(".csv").read_text().splitlines())
                )
                if len(rows) != runs:
                    raise ValueError("missing samples")
                for i, row in enumerate(rows, 1):
                    if [
                        int(row[k]) for k in ("run", "prompt_tokens", "decode_tokens")
                    ] != [i, p, n]:
                        raise ValueError("wrong workload")
                    sample = {s: float(row[s + "_ms"]) for s in stages}
                    if not all(math.isfinite(t) and t > 0 for t in sample.values()):
                        raise ValueError("invalid duration")
                    results[name].append({**sample, "rss": rss})
                for s in stages:
                    logits = np.fromfile(str(base) + "." + s, "<f4")
                    if len(logits) != 151936:
                        raise ValueError("wrong vocabulary")
                    if repeat and not compare(captures[name, s], logits)["exact"]:
                        raise ValueError("unstable logits")
                    captures[name, s] = logits
                print(base, rows[-1]["prompt_ms"], rows[-1]["decode_ms"], flush=True)
        report = {
            "workload": item,
            "context": context,
            "measurements": {},
            "agreement": {},
        }
        for s in stages:
            report["agreement"][s] = compare(
                captures["slie", s], captures["reference", s]
            )
        for name, values in results.items():
            stats = {"rss_mib": max(r["rss"] for r in values) / 2**20}
            for stage in stages:
                ms = statistics.median(r[stage] for r in values)
                stats[stage + "_ms"] = ms
                stats[stage + "_tps"] = 1000 * (p if stage == "prompt" else n) / ms
            report["measurements"][name] = stats
        reports.append(report)
        if digest(model) != source or any(
            digest(paths[k]) != v for k, v in hashes.items()
        ):
            raise RuntimeError("inputs changed")
        (root / "report.json").write_text(
            json.dumps(
                {
                    "model": source,
                    "binaries": hashes,
                    "llama": args.llama,
                    "passes": args.passes,
                    "slie_rows": args.rows,
                    "slie_mapped_weights": args.mapped_weights,
                    "reference_slie_mapped_weights": args.reference_mapped_weights,
                    "slie_tensor_gate_128": args.tensor_gate_128,
                    "slie_odd_head": args.odd_head,
                    "slie_cpu_i8mm": args.i8mm,
                    "cases": reports,
                },
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+", help="backend,prompt,decode,runs")
    parser.add_argument("--slie", type=Path, default=Path("build-context/slie-bench"))
    parser.add_argument(
        "--reference", type=Path, default=Path("build-context/llama-baseline")
    )
    parser.add_argument("--llama", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--passes", type=int, choices=range(1, 11), default=2)
    parser.add_argument("--rows", type=int, choices=[256, 512, 1024], default=256)
    parser.add_argument("--mapped-weights", action="store_true")
    parser.add_argument("--reference-mapped-weights", action="store_true")
    parser.add_argument("--tensor-gate-128", action="store_true")
    parser.add_argument("--odd-head", action="store_true")
    parser.add_argument("--i8mm", action="store_true")
    run(parser.parse_args())
