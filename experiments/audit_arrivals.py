"""Audit rate-controlled runs against a complete reference on identical prompts."""
import argparse
from heapq import heappop, heappush
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.arrival_clock import burst_size, scheduled
from experiments.http_load import quantiles
from experiments.arrival_load import gaps, summarize, workload, long_prompt, on_time


def prompt_classes(config, split_cache):
    lengths = ("short", "long") if config.get("mixed") else ("short",)
    if not split_cache:
        return lengths
    return tuple(f"{length}_{route}" for length in lengths for route in ("shared", "private"))


def by_length(data, *, latency=False, split_cache=False):
    """Use the offered prompt class even if the request was rejected."""
    config = data["config"]
    result = {}
    if split_cache:
        # The synthetic workload alternates public and private prompts.
        # Assign by offer ID so HTTP 429s stay in the correct denominator.
        for parity, route in enumerate(("shared", "private")):
            rows = [r for r in data["rows"] if r["id"] % 2 == parity]
            expected = 64 if parity == 0 else 0
            if any(r["status"] == 200 and
                   (type(r.get("cached")) is not int or r["cached"] != expected) for r in rows):
                raise ValueError("missing or incorrect cache usage")
            classes = by_length(dict(config=config, rows=rows), latency=latency)
            for label, counts in classes.items():
                result[f"{label}_{route}"] = counts
        return result
    for label, is_long in (("short", False), ("long", True)):
        offered = [r for r in data["rows"]
                   if (config.get("mixed", False) and long_prompt(r["id"])) == is_long]
        completed = [r for r in offered if r["status"] == 200]
        timely = sum(on_time(r, config) for r in completed)
        result[label] = dict(offered=len(offered), on_time=timely, late=len(completed)-timely,
                             rejected=len(offered)-len(completed))
        if latency:
            for key, field in (("first_ms", "first"), ("completion_ms", "elapsed")):
                result[label][key] = quantiles([r[field] for r in completed]) if completed else None
    return result


def deadline_breakdown(data):
    """Count overlapping misses once, with the measured post-first response held fixed."""
    config = data["config"]
    counts = {}
    remaining = 0
    for row in data["rows"]:
        if row["status"] == 429:
            label = "rejected"
        elif row["status"] == 200:
            failures = []
            if row["first"] * 1000 > config["first_ms"]:
                failures.append("first")
            if row["elapsed"] * 1000 > config["complete_ms"]:
                failures.append("completion")
            if config.get("gap_ms") is not None and max(gaps(row), default=0) * 1000 > config["gap_ms"]:
                failures.append("gap")
            label = "+".join(failures) or "on_time"
            # Moving the entire response earlier cannot shorten a visible gap.
            if "gap" in failures or (row["elapsed"] - row["first"]) * 1000 > config["complete_ms"]:
                remaining += 1
        else:
            raise ValueError("unexpected response status")
        counts[label] = counts.get(label, 0) + 1
    return dict(outcomes=counts, late_even_with_instant_start=remaining)


class ResponseProgress:
    """Attribute actual client events to windows, including earlier offers."""
    def __init__(self, config, split_cache):
        self.config = config
        self.split_cache = split_cache
        self.pending = {label: {"first": [], "complete": [], "reject": []}
                        for label in prompt_classes(config, split_cache)}

    def offer(self, row, due):
        i = row["id"]
        label = "long" if self.config.get("mixed") and long_prompt(i) else "short"
        if self.split_cache:
            label += "_private" if i % 2 else "_shared"
        events = self.pending[label]
        if row["status"] == 200:
            heappush(events["first"], due + row["first"])
            heappush(events["complete"], due + row["elapsed"])
        else:
            heappush(events["reject"], due + row["elapsed"])

    def through(self, right):
        # Events exactly at the boundary count now. Offers from the next
        # window have not been inserted, even when their latency is zero.
        progress = {}
        for label, events in self.pending.items():
            counts = {}
            for kind, heap in events.items():
                before = len(heap)
                while heap and heap[0] <= right:
                    heappop(heap)
                counts[kind] = before - len(heap)
            progress[label] = dict(first_events=counts["first"], completed=counts["complete"],
                                   rejected=counts["reject"],
                                   awaiting_response=len(events["first"]) + len(events["reject"]),
                                   streaming=len(events["complete"]) - len(events["first"]))
        return progress


def by_window(data, size, *, occupancy=False, by_class=False, split_cache=False):
    """Count unfinished HTTP responses at each scheduled arrival boundary."""
    rows, config = data["rows"], data["config"]
    rate = config["rate"]
    if size < 1 or not 0 < rate < math.inf:
        raise ValueError("positive window size and finite positive rate required")
    width = burst_size(config, len(rows))
    if size < len(rows) and size % width:
        raise ValueError("window splits a burst")
    # elapsed includes launch lag. Responses can complete out of order.
    progress = ResponseProgress(config, split_cache) if by_class or split_cache else None
    ends = []
    oldest = 0
    result = []
    for start in range(0, len(rows), size):
        group = rows[start:start+size]
        end = start + len(group)
        # Only insert this group. A zero-duration response in the following
        # group must never cancel unfinished work at the current boundary.
        left, right = start/rate, end/rate
        area = len(ends)*(right-left)
        for r in group:
            due = scheduled(r["id"], config)
            heappush(ends, due+r["elapsed"])
            if progress is not None:
                progress.offer(r, due)
            area += right-due
        while ends and ends[0] <= right:
            area -= right-heappop(ends)
        completed = [r for r in group if r["status"] == 200]
        timely = sum(on_time(r, config) for r in completed)
        result.append(dict(offered_through=end, on_time=timely, late=len(completed)-timely,
                           rejected=len(group)-len(completed),
                           outstanding=len(ends)))
        if progress is not None:
            result[-1]["progress"] = progress.through(right)
            classes = by_length(dict(config=config, rows=group), latency=True, split_cache=split_cache)
            result[-1]["classes"] = {k:classes[k] for k in prompt_classes(config, split_cache)}
        if occupancy:
            while oldest < end and scheduled(oldest, config) + rows[oldest]["elapsed"] <= right:
                oldest += 1
            result[-1].update(mean_outstanding=max(0.,area/(right-left)),
                              oldest_outstanding_ms=1000*(right-scheduled(oldest, config)))
    return result


def windows(run, size, *, split_cache=False):
    """Integrate unfinished requests over each interval, including earlier arrivals."""
    rows = run["rows"]
    if type(size) is not int or size <= 0 or len(rows) % size or len(rows) < 2*size:
        raise ValueError("need at least two full windows and no remainder")
    counts = by_window(run, size, occupancy=True, by_class=True, split_cache=split_cache)
    for record in counts:
        if any(not c["offered"] for c in record["classes"].values()):
            raise ValueError("every window must cover every prompt class")
    return counts


def audit(data, reference, *, allow_prefix=False):
    args = argparse.Namespace(**data["config"])
    rows = data["rows"]
    timings = data["timing_seconds"]
    if not 0 < args.rate < math.inf:
        raise ValueError("invalid arrival rate")
    if not math.isfinite(data["elapsed"]) or data["elapsed"] <= 0:
        raise ValueError("invalid elapsed time")
    if any(len(t) != 3 or any(not 0 <= x < math.inf for x in t) for t in timings):
        raise ValueError("invalid native timing")
    if summarize(args,rows,timings,data["elapsed"]) != data["summary"]:
        raise ValueError("summary mismatch")
    replicas = getattr(args,"replicas",1)
    states = [data["final"]] if replicas == 1 else data["final"]
    if len(states) != replicas or any(
            s["active"] or s["queued"] or s["resident"] != 64 or s["reserved"] != 64
            or not 1 <= s["peak_active"] <= args.active for s in states):
        raise ValueError("worker state")
    if "routing_weight" in data["config"] and any(s.get("pending_prefill") != 0 for s in states):
        raise ValueError("undrained prompt positions")
    if "replicas" in data["config"]:
        counts = data["per_worker"]
        if (len(counts) != replicas or any(type(n) is not int or n < 0 for n in counts)
                or sum(counts) != len(timings)):
            raise ValueError("worker coverage")
    mixed = getattr(args,"mixed",False)
    for key in ("max_tokens","gap_ms"):
        if data["config"].get(key) != reference["config"].get(key):
            raise ValueError("different generation cap or latency target")
    if mixed != reference["config"].get("mixed",False):
        raise ValueError("different prompt mix")
    if (len(rows)!=len(reference["rows"]) and not allow_prefix
            or len(reference["rows"])!=reference["config"]["requests"]):
        raise ValueError("different workload length")
    for key in ("model","backend","kv_format","first_ms","complete_ms"):
        if data["config"][key] != reference["config"][key]:
            raise ValueError("different workload")
    if len(reference["rows"]) < len(rows) or any(r["status"] != 200 for r in reference["rows"]):
        raise ValueError("reference must cover every prompt")
    for i,(row,base) in enumerate(zip(rows,reference["rows"])):
        # The request clock starts at its scheduled arrival. Reject truncated
        # wall durations even when the submitted summary was also recomputed.
        if (not 0 <= row["lag"] <= row["elapsed"] <= data["elapsed"]
                or scheduled(i, data["config"]) + row["elapsed"] > data["elapsed"] + 1e-6):
            raise ValueError("invalid HTTP timing")
        if row["status"] == 429:
            if any(k in row for k in ("count","digest","first","visible")):
                raise ValueError("partial rejection")
            continue
        if not row["lag"] <= row["first"] <= row["elapsed"]:
            raise ValueError("invalid first event")
        if mixed or "prompt_tokens" in base:
            if (row["cached"] != (64 if i%2 == 0 else 0)
                    or row["prompt_tokens"] != base["prompt_tokens"]
                    or (row["prompt_tokens"] >= 256) != (mixed and long_prompt(i))):
                raise ValueError("incorrect prompt length or prefix reuse")
        if not 1 <= row["count"] <= workload(i,mixed,getattr(args,"max_tokens",None))["max_tokens"]:
            raise ValueError("invalid token count")
        if (row["count"],row["digest"]) != (base["count"],base["digest"]):
            raise ValueError(f"changed completion at {i}")
    if data["config"].get("trace_ticks"):
        from experiments.tick_trace import analyze
        analyze(data)
    elif "ticks" in data or data["config"].get("trace_delivery") or any("writes" in r for r in rows):
        raise ValueError("unexpected tick trace")
    return data["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadlines", action="store_true")
    parser.add_argument("--by-length", action="store_true")
    parser.add_argument("--split-cache", action="store_true",
                        help="report lengths separately for shared and private prompts")
    parser.add_argument("--window-requests", type=int, help="group arrivals by request count")
    parser.add_argument("reference",type=Path)
    parser.add_argument("others",type=Path,nargs="*")
    args = parser.parse_args()
    if args.window_requests is not None and args.window_requests < 1:
        parser.error("window size must be positive")
    ref = json.loads(args.reference.read_text())
    for path in (args.reference,*args.others):
        data = json.loads(path.read_text())
        result = audit(data,ref)
        print(path.name, result["completed"], "outputs matched,", result["rejected"], "rejected")
        if args.deadlines:
            print(json.dumps(deadline_breakdown(data)))
        if args.by_length or args.split_cache:
            print(json.dumps(by_length(data, latency=True, split_cache=args.split_cache)))
        if args.window_requests:
            print(json.dumps(by_window(data, args.window_requests, by_class=args.by_length,
                                       split_cache=args.split_cache)))
