"""Compare audited load samples against a deadline target for each prompt class."""
import argparse
from bisect import bisect_right
import hashlib
import json
import math
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.arrival_clock import burst_size, scheduled
from experiments.audit_arrivals import audit, by_length, by_window, prompt_classes, windows
from experiments.arrival_load import gaps


def check_build(sample, reference):
    if "build" not in sample and "build" not in reference:
        return  # Legacy records can only be compared to other legacy records.
    build = sample.get("build")
    if not isinstance(build, dict) or build != reference.get("build"):
        raise ValueError("different build or runtime")
    if "neon_disabled" in build and type(build["neon_disabled"]) is not bool:
        raise ValueError("invalid SIMD setting")
    keys = ["model_sha256", "engine_sha256"]
    if "schema" in build or "serving_sha256" in build:
        if type(build.get("schema")) is not int or build["schema"] != 2 or "neon_disabled" not in build:
            raise ValueError("invalid serving fingerprint schema")
        keys.append("serving_sha256")
    for key in keys:
        if not isinstance(build.get(key), str) or not re.fullmatch("[0-9a-f]{64}", build[key]):
            raise ValueError("invalid build digest")
    if any(not isinstance(build.get(k), str) or not build[k]
           for k in ("machine", "system", "release", "python")) or "threads" not in build or (
            build["threads"] is not None and not isinstance(build["threads"], str)):
        raise ValueError("missing runtime metadata")


def misses(run):
    # Count each late stream once per missed deadline. A stream can miss several.
    config = run["config"]
    ok = [r for r in run["rows"] if r["status"] == 200]
    gap = config.get("gap_ms")
    return dict(rejected=len(run["rows"])-len(ok),
                first=sum(r["first"]*1000 > config["first_ms"] for r in ok),
                completion=sum(r["elapsed"]*1000 > config["complete_ms"] for r in ok),
                gap=None if gap is None else sum(max(gaps(r),default=0)*1000 > gap for r in ok))


def backlog(run):
    """Peak requests due but unfinished, and time beyond the offered interval."""
    rate=run["config"]["rate"]
    width=burst_size(run["config"],len(run["rows"]))
    ends=sorted(scheduled(r["id"],run["config"])+r["elapsed"] for r in run["rows"])
    # Between arrivals only completions can change the count. A tie releases capacity first.
    peak=max(i+width-bisect_right(ends,i/rate) for i in range(0,len(ends),width))
    return peak,1000*max(0,ends[-1]-len(ends)/rate)


def compare(samples, minimum, repeats, max_rss_bytes=None, max_drain_ms=None, *, split_cache=False, window_requests=None):
    if max_drain_ms is not None and (type(max_drain_ms) not in (int,float) or not 0 <= max_drain_ms < math.inf):
        raise ValueError("expected a finite nonnegative drain budget in milliseconds")
    if max_rss_bytes is not None and (type(max_rss_bytes) is not int or max_rss_bytes <= 0):
        raise ValueError("expected a positive resident memory budget in bytes")
    if not 0 < minimum <= 1 or repeats < 1 or not samples:
        raise ValueError("require samples, a positive repeat count and a fraction in (0,1]")
    groups = {}
    settings = None
    for sample in samples:
        config = sample["config"].copy()
        # Older Metal logs predate the opt-in setting and used one page.
        if config.get("backend") == "metal" and config.get("metal_prefill_pages") is None:
            config["metal_prefill_pages"] = 1
        for knob in ("pending_limit","prompt_lead_us","mixed_target","decode_reserve"):
            if config.get(knob)==0:
                config.pop(knob)
        for flag in ("metal_join_pages","prefer_short_prompts","metal_backfill","trace_delivery"):
            if config.get(flag) is False:
                config.pop(flag)
        rate = config.pop("rate")
        if not 0 < rate < math.inf:
            raise ValueError("invalid offered rate")
        if settings is not None and config != settings:
            raise ValueError("vary only the offered rate")
        settings = config
        groups.setdefault(rate, []).append(sample)
    rates = []
    for rate, runs in sorted(groups.items()):
        if len(runs) < repeats:
            raise ValueError(f"too few repeats at {rate}")
        classes = [by_length(run, split_cache=split_cache) for run in runs]
        labels = prompt_classes(settings, split_cache)
        if any(not c[k]["offered"] for c in classes for k in labels):
            raise ValueError("empty prompt class")
        worst = {k: min(c[k]["on_time"]/c[k]["offered"] for c in classes) for k in labels}
        durations = [max(run["elapsed"], settings["requests"]/rate) for run in runs]
        throughput = min(run["summary"]["on_time"]/duration
                         for run,duration in zip(runs,durations))
        class_rates = {k:min(c[k]["on_time"]/duration for c,duration in zip(classes,durations))
                       for k in labels}
        peaks = [run.get("peak_rss_bytes") for run in runs]
        if any(p is not None and (type(p) is not int or p <= 0) for p in peaks):
            raise ValueError("invalid peak resident memory")
        peak = max(peaks) if None not in peaks else None
        memory_ok = max_rss_bytes is None or (peak is not None and peak <= max_rss_bytes)
        outstanding = max(by_window(run,settings["requests"])[0]["outstanding"] for run in runs)
        pending, drains = zip(*(backlog(run) for run in runs))
        drain_ok = max_drain_ms is None or max(drains) <= max_drain_ms
        counts = [misses(run) for run in runs]
        worst_misses = {k: max(c[k] for c in counts) if v is not None else None
                        for k,v in counts[0].items()}
        details = {}
        window_ok = True
        if window_requests is not None:
            intervals = [w for run in runs for w in windows(run, window_requests, split_cache=split_cache)]
            fractions = {k:min(w["classes"][k]["on_time"]/w["classes"][k]["offered"]
                               for w in intervals) for k in labels}
            window_ok = min(fractions.values()) >= minimum
            details = dict(window_requests=window_requests, worst_window_fraction=fractions,
                           max_awaiting_response={k:max(w["progress"][k]["awaiting_response"]
                                                       for w in intervals) for k in labels},
                           max_streaming={k:max(w["progress"][k]["streaming"]
                                                for w in intervals) for k in labels})
        rates.append(dict(**details, worst_on_time_per_second_by_class=class_rates,peak_rss_bytes=peak,
                          peak_outstanding=max(pending), worst_drain_ms=max(drains), drain_ok=drain_ok,
                          worst_outstanding_at_end=outstanding,memory_ok=memory_ok,
                          worst_misses=worst_misses, rate=rate, repeats=len(runs), worst_fraction=worst,
                          worst_on_time_per_second=throughput, qualified=window_ok and memory_ok and drain_ok and min(worst.values()) >= minimum))
    best = max((r for r in rates if r["qualified"]),
               key=lambda r: r["worst_on_time_per_second"], default=None)
    return dict(config=settings, max_drain_ms=max_drain_ms,max_rss_bytes=max_rss_bytes, minimum=minimum, rates=rates, best_sampled_rate=best and best["rate"])


def rank_workers(samples, minimum, repeats, max_rss_bytes=None, max_drain_ms=None, *, split_cache=False, window_requests=None):
    """Compare only configurations tested on the same workload and offered rates."""
    knobs = {"active","queue","slots","pending_limit","max_bypasses","prompt_lead_us","replicas","independent","routing_weight",
             "metal_prefill_pages","metal_join_pages","prefer_short_prompts","metal_backfill","mixed_target","decode_reserve","decode_prefill_budget","prefill_budget"}
    grouped = {}
    workload = None
    for sample in samples:
        config = sample["config"].copy()
        if config.get("backend") == "metal" and config.get("metal_prefill_pages") is None:
            config["metal_prefill_pages"] = 1
        for knob in ("pending_limit","prompt_lead_us","mixed_target","decode_reserve"):
            if config.get(knob)==0:
                config.pop(knob)
        for flag in ("metal_join_pages","prefer_short_prompts","metal_backfill","trace_delivery"):
            if config.get(flag) is False:
                config.pop(flag)
        key = tuple(sorted((k,config.pop(k)) for k in knobs if k in config))
        config.pop("rate")
        if workload is not None and workload != config:
            raise ValueError("different workloads")
        workload = config
        grouped.setdefault(key,[]).append(sample)
    if not grouped:
        raise ValueError("missing worker samples")
    reports = []
    grid = None
    for key, runs in grouped.items():
        report = compare(runs,minimum,repeats,max_rss_bytes,max_drain_ms,split_cache=split_cache,window_requests=window_requests)
        tested = [(r["rate"],r["repeats"]) for r in report["rates"]]
        if grid is not None and grid != tested:
            raise ValueError("different rates or repeat counts")
        grid = tested
        reports.append(dict(settings=dict(key),rates=report["rates"]))
    choices = [dict(settings=r["settings"],**row) for r in reports for row in r["rates"]
               if row["qualified"]]
    best = max((r["worst_on_time_per_second"] for r in choices),default=None)
    return dict(workload=workload,max_drain_ms=max_drain_ms,max_rss_bytes=max_rss_bytes,minimum=minimum,workers=reports,
                leaders=[r for r in choices if r["worst_on_time_per_second"] == best])


def evaluate(reference, paths, minimum, repeats, workers=False, max_rss_bytes=None, max_drain_ms=None, *, split_cache=False, window_requests=None):
    def signature(sample):
        return hashlib.sha256(json.dumps(sample["rows"], sort_keys=True).encode()).digest()

    ref = json.loads(reference.read_text())
    audit(ref, ref)
    seen = {signature(ref)}
    samples = []
    for path in paths:
        sample = json.loads(path.read_text())
        key = signature(sample)
        if key in seen:
            raise ValueError("duplicate run")
        seen.add(key)
        check_build(sample, ref)
        audit(sample, ref)
        samples.append(sample)
    result = (rank_workers if workers else compare)(samples, minimum, repeats, max_rss_bytes, max_drain_ms, split_cache=split_cache, window_requests=window_requests)
    result["build"] = ref.get("build")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("samples", nargs="+", type=Path)
    parser.add_argument("--minimum", type=float, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", action="store_true")
    parser.add_argument("--window-requests", type=int,
                        help="require the minimum in each consecutive group of this many arrivals")
    parser.add_argument("--split-cache", action="store_true",
                        help="require each prompt length to pass separately with and without public prefix reuse")
    parser.add_argument("--max-rss-bytes", type=int, help="require measured peak process RSS within this budget")
    parser.add_argument("--max-drain-ms", type=float, help="require all responses by this many ms after the offered interval")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.reference, args.samples, args.minimum, args.repeats, args.workers, args.max_rss_bytes, args.max_drain_ms, split_cache=args.split_cache, window_requests=args.window_requests), indent=2))
