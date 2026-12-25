"""Compare independent loopback runs of different durations at a fixed arrival rate."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.audit_arrivals import audit, windows
from experiments.traffic import compare, check_build


def evaluate(reference, samples, size, minimum, repeats, max_drain_ms=None, *, split_cache=False):
    audit(reference, reference)
    if not reference.get("build"):
        raise ValueError("build identity required")
    groups = {}
    settings = None
    # Detect replayed runs, including an exact prefix clipped out of a longer run.
    starts = set()
    for sample in [reference, *samples]:
        check_build(sample, reference)
        audit(sample, reference, allow_prefix=True)
        key = json.dumps(sample["rows"][:size], sort_keys=True)
        if key in starts:
            raise ValueError("repeated first window")
        starts.add(key)
    for sample in samples:
        config = sample["config"].copy()
        count = config.pop("requests")
        if settings is not None and config != settings:
            raise ValueError("vary only the number of arrivals")
        settings = config
        groups.setdefault(count, []).append(sample)
    if len(groups) < 2 or len({len(group) for group in groups.values()}) != 1:
        raise ValueError("need matched repeat counts at multiple durations")
    durations = []
    for n, runs in sorted(groups.items()):
        summary = compare(runs, minimum, repeats, max_drain_ms=max_drain_ms, split_cache=split_cache)["rates"][0]
        batches = [windows(run, size, split_cache=split_cache) for run in runs]
        worst = {k:min(w["classes"][k]["on_time"]/w["classes"][k]["offered"]
                       for batch in batches for w in batch)
                 for k in summary["worst_fraction"]}
        peak_mean = max(w["mean_outstanding"] for batch in batches for w in batch)
        oldest = max(w["oldest_outstanding_ms"] for batch in batches for w in batch)
        durations.append(dict(requests=n, seconds=n/settings["rate"], overall=summary,
                              max_window_mean_outstanding=peak_mean, oldest_at_boundary_ms=oldest,
                              windows=batches, worst_window_fraction=worst,
                              passed=summary["qualified"] and min(worst.values()) >= minimum))
    return dict(build=reference["build"], config=settings, window_requests=size,
                minimum=minimum, max_drain_ms=max_drain_ms, durations=durations,
                passed=all(d["passed"] for d in durations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("samples", nargs="+", type=Path)
    parser.add_argument("--window-requests", type=int, required=True)
    parser.add_argument("--minimum", type=float, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-drain-ms", type=float)
    parser.add_argument("--split-cache", action="store_true",
                        help="check shared and private offers separately within every window")
    args = parser.parse_args()
    result = evaluate(json.loads(args.reference.read_text()),
                      [json.loads(p.read_text()) for p in args.samples],
                      args.window_requests, args.minimum, args.repeats, args.max_drain_ms, split_cache=args.split_cache)
    print(json.dumps(result, indent=2, allow_nan=False))
