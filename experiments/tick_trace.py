"""Audit synthetic scheduler traces and align client gaps to worker activity."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.arrival_clock import scheduled
from experiments.http_load import quantiles


def mixed_steps(workers, misses):
    """Count each step once even when multiple clients observe a long interval."""
    overlaps = Counter((m["worker"], j) for m in misses
                       for j in range(m["after"] + 1, m["through"] + 1))
    buckets = {}
    for worker, ticks in enumerate(workers):
        for j,t in enumerate(ticks):
            if not t["decode"] or not t["prefill"]:
                continue
            k = t["prefill"], t["decode"]
            bucket = buckets.setdefault(k, dict(prefill_tokens=k[0], decode_rows=k[1],
                                                ticks=0, overlapping_ticks=0, max_intervals=0))
            count = overlaps[worker,j]
            bucket["ticks"] += 1
            bucket["overlapping_ticks"] += int(count > 0)
            bucket["max_intervals"] = max(bucket["max_intervals"], count)
    return [buckets[k] for k in sorted(buckets)]


def page_steps(workers):
    """One full intermediate Metal page, excluding ticks with any first-token event."""
    buckets = {}
    for ticks in workers:
        for tick in ticks:
            if tick["prefill"] != 64 or any(n == 1 for _,n,_ in tick["events"]):
                continue
            kind = "with_decode" if tick["decode"] else "isolated"
            buckets.setdefault(kind, []).append(tick)
    result = {}
    for kind, ticks in buckets.items():
        result[kind] = dict(
            ticks=len(ticks), min_decode=min(t["decode"] for t in ticks),
            max_decode=max(t["decode"] for t in ticks),
            wall_ms=quantiles([t["end"]-t["begin"] for t in ticks]),
            gpu_sum_ms=None if any(t["missing"] for t in ticks) else
                quantiles([t["gpu_ns"]/1e9 for t in ticks]))
    return result


def cpu_gap_summary(workers, misses, limit):
    """Deduplicate native intervals shared by concurrent streams."""
    counts = Counter((m["worker"], m["after"], m["through"]) for m in misses)
    spans = []
    for (worker, after, through), streams in sorted(counts.items()):
        ticks = workers[worker]
        group = ticks[after+1:through+1]
        native = ticks[through]["native_return"] - ticks[after]["native_return"]
        busy = math.fsum(t["native_return"]-t["begin"] for t in group)
        spans.append(dict(worker=worker, after=after, through=through, streams=streams,
                          prefill=sum(t["prefill"] for t in group),
                          decode=sum(t["decode"] for t in group),
                          native_interval_ms=native*1000, native_work_ms=busy*1000,
                          between_calls_ms=(native-busy)*1000))
    return dict(intervals=spans,
                native_late=sum(m["native_gap_ms"] > limit for m in misses),
                work_alone_late=sum(s["streams"] for s in spans if s["native_work_ms"] > limit))


def check_short_prompt_step(rows, chunks, progress, width):
    """Check observed prompt-only work using progress after the current tick."""
    spare = width-len(chunks)
    candidates = []
    long = False
    for i, n in chunks:
        private = rows[i]["prompt_tokens"]-rows[i]["cached"]
        left = private-progress[i]
        if left < 0:
            raise ValueError("excess CPU prompt work")
        if private > width:
            long = True
        else:
            candidates.append(left+n)
    if not long or not candidates or min(candidates)>spare+1:
        return False
    # Use sizes here. HTTP offer IDs need not follow native submission order.
    expected = []
    for length in sorted(candidates):
        if length-1>spare:
            break
        spare -= length-1
        expected.append(length)
    completed = []
    for i,n in chunks:
        private = rows[i]["prompt_tokens"]-rows[i]["cached"]
        if private<=width and progress[i]==private:
            completed.append(n)
        elif n!=1:
            raise ValueError("unexpected extra CPU prompt work")
    if sorted(completed)!=expected:
        raise ValueError("short prompt completion mismatch")
    return True


def analyze(data):
    config = data["config"]
    cpu = config.get("backend") == "cpu"
    prefer = config.get("prefer_short_prompts", False)
    if type(prefer) is not bool or (prefer and not cpu):
        raise ValueError("invalid short prompt preference")
    target = config.get("mixed_target", 0)
    if type(target) is not int or (target and (not cpu or not 2 <= target <= 64)):
        raise ValueError("invalid CPU mixed target")
    rows = {r["id"]:r for r in data["rows"] if r["status"] == 200}
    workers = data["ticks"]
    if (not config.get("trace_ticks") or len(workers) != config["replicas"]
            or len(data["per_worker"]) != len(workers)):
        raise ValueError("worker trace coverage")
    traced = config.get("trace_delivery",False)
    if type(traced) is not bool or any(("writes" in r) != (traced and r["status"]==200)
                                      for r in data["rows"]):
        raise ValueError("write trace coverage")
    seen = Counter()
    owners = {}
    visible = {i:[] for i in rows}
    totals = Counter()
    groups = {}
    split_fields = ("submit_ns","wake_ns","invalid")
    split = any(any(key in t for key in split_fields) for ticks in workers for t in ticks)
    reasons = any("overlap" in t or "outside" in t for ticks in workers for t in ticks)
    if reasons and not split:
        raise ValueError("timing reasons without coverage")
    for w,ticks in enumerate(workers):
        prev = 0
        prefill = 0
        local = set()
        pending = Counter()
        decoding = set()
        for j,t in enumerate(ticks):
            if not prev <= t["begin"] < t["end"] <= data["elapsed"]:
                raise ValueError("invalid tick clock")
            if ("native_return" in t) != traced or (traced and (
                    type(t["native_return"]) not in (int,float) or
                    not t["begin"] <= t["native_return"] <= t["end"])):
                raise ValueError("invalid native return")
            prev = t["end"]
            counters = ("commands","gpu_ns","missing")
            for field in ("prefill","decode") + (() if cpu else counters):
                if type(t.get(field)) is not int or t[field] < 0:
                    raise ValueError("invalid work counter")
                totals[field] += t[field]
            if cpu:
                if split or reasons or any(key in t for key in counters):
                    raise ValueError("Metal counters on CPU")
                if t["prefill"] + t["decode"] > 64:
                    raise ValueError("CPU dispatch too wide")
                if target and decoding:
                    # Infer live decoders from the preceding emissions, including
                    # rows rotated out of a full 64-position dispatch.
                    room = max(1, target - len(decoding))
                    if t["prefill"] > room:
                        raise ValueError("CPU mixed target exceeded")
                    if t["decode"] != min(len(decoding), 64 - t["prefill"]):
                        raise ValueError("CPU decoder lost a turn")
                # CPU prompts may span dispatches. Charge only uncached
                # positions and require the last chunk at first emission.
                if not isinstance(t.get("chunks"), list):
                    raise ValueError("missing CPU prompt chunks")
                chunks = set()
                work = 0
                for i,n in t["chunks"]:
                    if (type(i) is not int or i not in rows or i in chunks or seen[i] or
                            owners.setdefault(i,w) != w or type(n) is not int or n <= 0):
                        raise ValueError("invalid CPU prompt chunk")
                    pending[i] += n
                    chunks.add(i)
                    work += n
                if work != t["prefill"]:
                    raise ValueError("CPU prompt work mismatch")
                if prefer and not t["decode"]:
                    width = config.get("prefill_budget", 0) or 64
                    if work > width:
                        raise ValueError("CPU prompt budget exceeded")
                    if check_short_prompt_step(rows, t["chunks"], pending, width):
                        totals["short_prompt_steps"] += 1
            elif (t["missing"] > t["commands"] or
                    (not t["commands"]) != (t["prefill"]+t["decode"] == 0) or
                    (t["gpu_ns"] > 0) != (t["commands"] > t["missing"])):
                raise ValueError("inconsistent command counters")
            if split:
                for key in split_fields:
                    if type(t.get(key)) is not int or t[key]<0:
                        raise ValueError("invalid command timing counter")
                if not t["missing"] <= t["invalid"] <= t["commands"]:
                    raise ValueError("invalid timing coverage")
                if t["invalid"] == t["commands"] and (t["submit_ns"] or t["wake_ns"]):
                    raise ValueError("timing without valid commands")
                if reasons:
                    for key in ("overlap","outside"):
                        if type(t.get(key)) is not int or t[key]<0:
                            raise ValueError("invalid timing reason")
                        totals[key] += t[key]
                    if t["overlap"]+t["outside"]+t["missing"] != t["invalid"]:
                        raise ValueError("inconsistent timing reasons")
                totals["invalid"] += t["invalid"]
                if not t["invalid"]:
                    for key in ("submit_ns","wake_ns","gpu_ns","commands"):
                        totals["covered_"+key] += t[key]
                command_ns = t["submit_ns"] + t["gpu_ns"] + t["wake_ns"]
                bound = t.get("native_return",t["end"]) - t["begin"]
                if not t["invalid"] and command_ns > math.ceil(bound*1e9)+t["commands"]:
                    raise ValueError("command intervals exceed host time")
            prefill += t["prefill"]
            ids = set()
            decoded = 0
            for i,n,shown in t["events"]:
                if (type(i) is not int or i not in rows or i in ids or owners.setdefault(i,w) != w
                        or type(n) is not int or n != seen[i]+1 or type(shown) is not bool):
                    raise ValueError("invalid stream progress")
                if cpu and n == 1 and (i not in chunks or
                        pending.pop(i) != rows[i]["prompt_tokens"] - rows[i]["cached"]):
                    raise ValueError("inconsistent CPU first emission")
                if target:
                    if n == rows[i]["count"]:
                        decoding.discard(i)
                    else:
                        decoding.add(i)
                ids.add(i)
                local.add(i)
                seen[i] += 1
                decoded += n>1
                if shown:
                    visible[i].append((j,n))
            if decoded != t["decode"]:
                raise ValueError("decode accounting mismatch")
            if t["prefill"] or t["decode"]:
                label = "mixed" if decoded and t["prefill"] else "decode" if decoded else "prompt"
                groups.setdefault(label,[]).append(t)
        if (pending or len(local) != data["per_worker"][w] or
                prefill != sum(rows[i]["prompt_tokens"]-rows[i]["cached"] for i in local)):
            raise ValueError("prefill accounting mismatch")

    delivery = []
    stages = {label:{"native_to_worker":[],"worker_to_write":[],"write_to_client":[],"total":[]}
              for label in ("first","later")}
    misses = []
    limit = config["gap_ms"]
    for i,row in rows.items():
        if seen[i] != row["count"] or len(visible[i]) != len(row["visible"]):
            raise ValueError("incomplete stream trace")
        ticks = workers[owners[i]]
        last = None
        previous_parts = None
        previous_write = 0
        if traced and (not isinstance(row["writes"],list) or len(row["writes"])!=len(visible[i])):
            raise ValueError("missing visible writes")
        for ordinal,((j,n),offset) in enumerate(zip(visible[i],row["visible"])):
            received = scheduled(i,config)+offset
            delay = received-ticks[j]["end"]
            if not math.isfinite(delay) or delay < -1e-6:
                raise ValueError("client precedes worker")
            delivery.append(max(0,delay))
            if traced:
                entry = row["writes"][ordinal]
                if (not isinstance(entry,(list,tuple)) or len(entry)!=2 or
                        type(entry[0]) is not int or entry[0]!=n or
                        type(entry[1]) not in (float,int) or
                        not max(previous_write,ticks[j]["end"]) <= entry[1] <= received+1e-6):
                    raise ValueError("invalid visible write")
                previous_write = write = entry[1]
                native = ticks[j]["native_return"]
                parts = dict(native_to_worker=ticks[j]["end"]-native,
                             worker_to_write=write-ticks[j]["end"],
                             write_to_client=received-write,total=received-native)
                bucket = stages["first" if not ordinal else "later"]
                for key,value in parts.items():
                    bucket[key].append(max(0,value))
            if last is not None and limit is not None and (offset-last[1])*1000 > limit:
                k,previous_offset,previous_delay = last
                span = ticks[k+1:j+1]
                work = sum(t["end"]-t["begin"] for t in span)
                idle = ticks[j]["end"]-ticks[k]["end"]-work
                misses.append(dict(worker=owners[i],request=i,after=k,through=j,
                                   gap_ms=(offset-previous_offset)*1000,tick_ms=work*1000,
                                   between_ms=idle*1000,delivery_change_ms=(delay-previous_delay)*1000,
                                   prefill=sum(t["prefill"] for t in span),
                                   decode=sum(t["decode"] for t in span)))
                if not cpu:
                    misses[-1].update(gpu_sum_ms=sum(t["gpu_ns"] for t in span)/1e6,
                                      commands=sum(t["commands"] for t in span))
                if split and not any(t["invalid"] for t in span):
                    misses[-1].update(submit_ms=sum(t["submit_ns"] for t in span)/1e6,
                                      wake_ms=sum(t["wake_ns"] for t in span)/1e6)
                if traced:
                    # The native-return interval already includes work on any
                    # intervening tokens that did not produce visible text.
                    native_gap = native-ticks[k]["native_return"]
                    changes = {key:(parts[key]-previous_parts[key])*1000
                               for key in parts if key!="total"}
                    misses[-1].update(native_gap_ms=native_gap*1000,stage_change_ms=changes)
            if traced:
                previous_parts = parts
            last = j,offset,delay
    if len({m["request"] for m in misses}) != (data["summary"]["gap_misses"] or 0):
        raise ValueError("gap accounting mismatch")
    classes = {k:dict(ticks=len(group),wall_ms=quantiles([t["end"]-t["begin"] for t in group]),
                      gpu_sum_ms=None if cpu else quantiles([t["gpu_ns"]/1e9 for t in group]))
               for k,group in groups.items()}
    if split:
        for label,group in groups.items():
            covered = [t for t in group if not t["invalid"]]
            classes[label]["covered_ticks"] = len(covered)
            if covered:
                for key in ("submit","gpu","wake"):
                    classes[label]["covered_"+key+"_ms"] = quantiles(
                        [t[key+"_ns"]/1e9 for t in covered])
    widths = []
    busy = math.fsum(t["end"] - t["begin"] for group in groups.values() for t in group)
    for label, group in sorted(groups.items()):
        buckets = {}
        for tick in group:
            buckets.setdefault(tick["decode"], []).append(tick)
        for width, bucket in sorted(buckets.items()):
            durations = [t["end"] - t["begin"] for t in bucket]
            seconds = math.fsum(durations)
            widths.append(dict(kind=label, decode_rows=width, ticks=len(bucket),
                               prefill_tokens=sum(t["prefill"] for t in bucket),
                               worker_ms=seconds * 1000, busy_fraction=seconds / busy,
                               tick_ms=quantiles(durations)))
    stage_ms = {label:dict(chunks=len(group["total"]),
                            **{k:quantiles(v) for k,v in group.items()})
                for label,group in stages.items() if group["total"]}
    extra = {}
    if cpu and traced and limit is not None:
        extra["cpu_gaps"] = cpu_gap_summary(workers, misses, limit)
    return dict(**extra,totals=dict(totals),classes=classes,widths=widths,stage_ms=stage_ms,delivery_ms=quantiles(delivery) if delivery else None,
                page_steps={} if cpu else page_steps(workers), mixed_steps=mixed_steps(workers,misses),
                missed_intervals=misses,affected_ticks=len({(m["worker"],m["through"]) for m in misses}))


if __name__ == "__main__":
    from experiments.audit_arrivals import audit
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("sample",type=Path)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_text())
    sample = json.loads(args.sample.read_text())
    audit(ref,ref)
    audit(sample,ref)
    print(json.dumps(analyze(sample),indent=2))
