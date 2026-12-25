"""Reconstruct shared admission decisions, semantic outcomes and response times."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from statistics import median

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.replica_window import COUNT, WIDTH, TIMEOUT, FRESH, banks, workload, probe_tasks
from experiments.audit_probe_spacing import read, finite, latencies
from experiments.wording_eval import summary


def replay(data,orders,traces,limit,width):
    rows,rounds,stats = data["clients"],data["rounds"],data["stats"]
    if len(rows)!=sum(map(len,orders)) or not rounds:
        raise ValueError("incomplete workload")
    used = diverted = cursor = 0
    passes = 2
    previous = 0
    indices = [0,0]
    outstanding = [[],[]]
    stamps = set()
    for step,s in enumerate(rounds):
        ms = s["ms"]
        if not finite(ms) or ms<=previous:
            raise ValueError("invalid round clock")
        stamps.add(ms)
        lower = previous
        for j in (step%2,1-step%2):
            while len(outstanding[j])<width and indices[j]<len(orders[j]):
                i = indices[j]
                bank,name = orders[j][i]
                row = rows[cursor]
                cursor += 1
                if (row["worker"],row["step"],row["i"],row["bank"],row["name"])!=(j,step,i,bank,name):
                    raise ValueError("unexpected admission order")
                eligible = not bank.endswith("_controls")
                active = eligible and (limit is None or used<limit)
                if row["version"] is not active:
                    raise ValueError("wrong version")
                if active and limit is not None:
                    used += 1
                if eligible and not active:
                    diverted += 1
                trace = traces[bank]["scoped" if active else "base"]["traces"][name]
                expected = [list(event) for event in trace]
                expected[-1][-1] = "length"
                if row["trace"]!=expected:
                    raise ValueError("trace mismatch")
                times = row["times"]
                if (len(times)!=len(trace) or not all(map(finite,[row["began"],*times]))
                        or not lower<=row["began"]<ms<=times[0]
                        or any(a>=b for a,b in zip(times,times[1:]))):
                    raise ValueError("invalid response clock")
                lower = row["began"]
                outstanding[j].append(times[-1])
                indices[j] += 1
            outstanding[j] = [end for end in outstanding[j] if end>ms]
        # Exactly one pass per replica is needed to restore the allowance.
        if type(s["passes"])!=int or not passes<=s["passes"]<=passes+2:
            raise ValueError("invalid replica pass count")
        if s["passes"]//2>passes//2:
            used = 0
        passes = s["passes"]
        if (s["used"]!=used or s["diverted"]!=diverted or
                (passes%2 and not s["pending"])):
            raise ValueError("inconsistent window")
        previous = ms
    if (cursor!=len(rows) or any(outstanding) or any(t not in stamps for r in rows for t in r["times"])
            or passes<4 or passes%2 or rounds[-1]["pending"] or stats["quality_pending"]
            or stats["quality_failed"] or stats["rollbacks"] or stats["quality_passed"]!=passes
            or stats["quality_budget_used"]!=used or stats["quality_diverted"]!=diverted
            or len(stats["workers"])!=2 or any(w[k] for w in stats["workers"]
              for k in ("active","queued","reserved","resident","quality_pending"))):
        raise ValueError("incomplete drain")
    # Older serial measurements predate per-worker diversion counters.
    if "quality_eligible" in stats:
        for j,w in enumerate(stats["workers"]):
            eligible = [r for r in rows if limit and r["worker"]==j
                        and not r["bank"].endswith("_controls")]
            if (w["worker_quality_eligible"]!=len(eligible)
                    or w["worker_quality_diverted"]!=sum(not r["version"] for r in eligible)):
                raise ValueError("worker diversion counters")
        if stats["quality_eligible"]!=sum(w["worker_quality_eligible"] for w in stats["workers"]):
            raise ValueError("deployment diversion counters")
    return rows


def windows(rounds,limit):
    # Enclose the limit-reaching submission and the last replica pass at
    # round boundaries. This includes client work in the same rounds.
    spans = []
    first = None
    passes = 2
    if limit is not None:
        for i,s in enumerate(rounds):
            if first is None and s["used"]==limit:
                first = i
            if s["passes"]//2>passes//2 and first is not None:
                start = rounds[first-1]["ms"] if first else 0
                spans.append(dict(ticks=i-first+1,ms=round(s["ms"]-start,2)))
                first = None
            passes = s["passes"]
        if first is not None:
            raise ValueError("unfinished verification window")
    return spans


def paired_answers(rows,correct):
    pairs = {}
    for row in rows:
        key = row["bank"],row["name"]
        pair = pairs.setdefault(key,{})
        if row["worker"] in pair:
            raise ValueError("duplicate worker response")
        pair[row["worker"]] = row
    changed = split = different = 0
    for pair in pairs.values():
        if set(pair)!={0,1}:
            raise ValueError("missing worker response")
        left,right = pair[0],pair[1]
        split += left["version"]!=right["version"]
        changed += left["trace"]!=right["trace"]
        different += correct(left)!=correct(right)
        if left["version"]==right["version"] and left["trace"]!=right["trace"]:
            raise ValueError("same-version replica disagreement")
    return dict(prompts=len(pairs),split_version=split,changed_trace=changed,
                different_correctness=different)


def audit(folder,limit,digest,groups,*,data=None):
    if data is None:
        data = read(folder,"traffic")
    evaluation = read(folder,"evaluation")
    traces = evaluation["traces"]
    if data["stats"]["version"]!=digest or read(folder,"evidence")["evidence"]["digest"]!=digest:
        raise ValueError("unmatched release")
    rows = replay(data,workload(groups),traces,limit,WIDTH)
    passed = {}
    for bank in ("primary","confirmation","primary_controls","confirmation_controls"):
        for version in ("base","scoped"):
            passed[bank,version] = set(summary(groups[bank],traces[bank][version])["passed"])
        if bank.endswith("_controls") and traces[bank]["base"]!=traces[bank]["scoped"]:
            raise ValueError("changed controls")
    def correct(r,arm):
        return r["name"] in passed[r["bank"],arm]
    bits = [r for r in rows if not r["bank"].endswith("_controls")]
    controls = [r for r in rows if r["bank"].endswith("_controls")]
    lost = [r for r in bits if not r["version"] and correct(r,"scoped") and not correct(r,"base")]
    last = max(r["times"][-1] for r in rows)
    def served(r):
        return correct(r,"scoped" if r["version"] else "base")
    if any(correct(r,"base") and not correct(r,"scoped") for r in bits):
        raise ValueError("adapter failed retention")
    completed = sum(map(served,rows))
    clients_ms = data["rounds"][-1]["ms"]
    return dict(limit=limit,windows=windows(data["rounds"],limit),diverted=sum(not r["version"] for r in bits),
                diverted_by_worker=[sum(not r["version"] and r["worker"]==j for r in bits) for j in (0,1)],
                base_correct=sum(correct(r,"base") for r in bits),
                served_correct=sum(map(served,bits)),paired=paired_answers(bits,served),
                correct_by_worker=[sum(served(r) for r in bits if r["worker"]==j) for j in (0,1)],
                correct_per_second=round(1000*completed/last,3),
                correct_per_second_with_drain=round(1000*completed/clients_ms,3),
                control_correct=sum(correct(r,"base") for r in controls),
                lost=len(lost),unique_lost=len({r["name"] for r in lost}),
                suites=data["stats"]["quality_passed"]//2-1,
                latency_ms=latencies(rows),last_ms=last,drain_ms=data["rounds"][-1]["ms"]-last,
                processed=sum(w["processed"] for w in data["stats"]["workers"]))


def latency_failure(data,limit,digest):
    stats,log,rounds = data["stats"],data["audit"],data["rounds"]
    if (len(log)<2 or log[-2][3:]!=["promote",digest] or log[-1][3:]!=["first-token-latency","0"*64]
            or stats["version"]!="0"*64 or stats["rollbacks"]!=1 or stats["quality_failed"]
            or stats["quality_pending"] or stats["quality_passed"]!=2
            or len(stats["workers"])!=2 or any(w["quality_pending"] for w in stats["workers"])
            or not rounds or len(rounds)!=data["step"] or not rounds[-1]["pending"]
            or rounds[-1]["used"]!=limit or not finite(data["ms"]) or data["ms"]<=rounds[-1]["ms"]
            or stats["quality_eligible"]-stats["quality_diverted"]!=limit
            or not limit<=stats["quality_eligible"]<=data["admitted"]<96):
        raise ValueError("invalid latency rollback")
    return dict(outcome="first-token-latency",admitted=data["admitted"],
                observed_ms=data["ms"],step=data["step"])


def check_dispatch(data,batch,prefill,probe_count,at_dispatch=False,pace=0):
    rounds = data["rounds"]
    suites = data["stats"]["quality_passed"]//2-1
    peaks = []
    for j,samples in enumerate(data["samples"]):
        if len(samples)!=len(rounds):
            raise ValueError("missing dispatch")
        seen,previous = set(),{}
        peak_running = peak_prefill = 0
        last_start = None
        streaming_starts = 0
        for step,(sample,r) in enumerate(zip(samples,rounds,strict=True)):
            clients = [c for c in data["clients"] if c["worker"]==j]
            waiting = sum(c["step"]<=step and c["times"][0]>=r["ms"] for c in clients)
            if sample["waiting"]!=waiting:
                raise ValueError("waiting count")
            current = {}
            for key,index,pending in sample["probes"]:
                if type(pending)!=bool or key in current:
                    raise ValueError("invalid probe state")
                if key not in previous:
                    if key in seen or not pending or index!=len(seen)%probe_count:
                        raise ValueError("skipped or repeated probe")
                    seen.add(key)
                elif previous[key][0]!=index or (pending and not previous[key][1]):
                    raise ValueError("probe went backwards")
                current[key] = index,pending
            # Previously admitted prompts may outlive the target. Enforce
            # headroom only when at least one new prompt was dispatched.
            added = current.keys()-previous.keys()
            if added and pace:
                if any(c["times"][0]<r["ms"]<=c["times"][-1] for c in clients):
                    if len(added)>1 or (last_start is not None and step-last_start<pace):
                        raise ValueError("private prompts not paced during decode")
                    streaming_starts += 1
                last_start = step
            if at_dispatch and prefill is not None and added:
                if sum(p for _,p in current.values())>max(1,prefill-waiting):
                    raise ValueError("ignored waiting clients")
            peak_running = max(peak_running,len(current))
            peak_prefill = max(peak_prefill,sum(p for _,p in current.values()))
            previous = current
        if len(seen)!=suites*probe_count or (prefill is not None and peak_prefill>prefill) or peak_running>batch:
            raise ValueError("invalid coverage or private concurrency")
        peaks.append(dict(running=peak_running,prefill=peak_prefill,probes=len(seen)))
        if pace:
            peaks[-1]["streaming_starts"] = streaming_starts
    if len(peaks)!=2:
        raise ValueError("missing replica")
    return peaks


def matched_clients(cohorts):
    """Compare the same request positions routed to the same version in all arms."""
    indexed = []
    for rows in cohorts:
        by_id = {(r["worker"],r["i"]):r for r in rows}
        if len(by_id)!=len(rows) or (indexed and by_id.keys()!=indexed[0].keys()):
            raise ValueError("client correspondence")
        indexed.append(by_id)
    common = []
    for key,first in indexed[0].items():
        rows = [arm[key] for arm in indexed]
        if any((r["bank"],r["name"])!=(first["bank"],first["name"]) for r in rows):
            raise ValueError("prompt correspondence")
        if any(r["version"]!=first["version"] for r in rows):
            continue
        if any(r["trace"]!=first["trace"] for r in rows):
            raise ValueError("same-version answer changed")
        common.append(key)
    if not common:
        raise ValueError("empty matched cohort")
    def elapsed(r):
        return r["times"][-1]-r["began"]
    results = []
    for arm in indexed:
        deltas = [elapsed(arm[k])-elapsed(indexed[0][k]) for k in common]
        results.append(dict(matched=len(common),on_adapter=sum(arm[k]["version"] for k in common),
                            faster=sum(t<0 for t in deltas),median_change_ms=round(median(deltas),2),
                            latency_ms=latencies([arm[k] for k in common])))
    return results


def compare(folders,*,batches=False,include_latency_rollback=False):
    groups = banks(FRESH)
    plans = [read(f,"protocol") for f in folders]
    for p in plans:
        p.setdefault("batch",1)
        p.setdefault("prefill",None)
        p.setdefault("at_dispatch",False)
        p.setdefault("pace",0)
    plan = plans[0]
    if batches:
        if (len(plans)<2 or plan["batch"]!=1 or plan["prefill"] is not None or plan["pace"]!=0 or
                any(type(p["batch"])!=int or not 1<=p["batch"]<=64 or
                    (p["prefill"] is not None and
                     (type(p["prefill"])!=int or not 1<=p["prefill"]<=64)) or
                    type(p["pace"])!=int or p["pace"]<0 or (p["pace"] and not p["at_dispatch"]) or
                    type(p["at_dispatch"])!=bool or (p["at_dispatch"] and p["prefill"] is None and not p["pace"]) or
                    p!=dict(plan,batch=p["batch"],prefill=p["prefill"],
                            at_dispatch=p["at_dispatch"],pace=p["pace"]) for p in plans)
                or len({(p["batch"],p["prefill"],p["at_dispatch"],p["pace"]) for p in plans})!=len(plans)):
            raise ValueError("unmatched batch settings")
    elif len(plans)!=2 or dict(plan,limit=None)!=plans[1]:
        raise ValueError("unmatched protocol")
    if (plan["limit"]!=COUNT or plan["count"]!=COUNT
            or plan["timeout_ms"]!=TIMEOUT or plan["width"]!=WIDTH
            or plan["probes"]!=[p.prompt for p in probe_tasks()]
            or plan["workload"]!=[[list(t) for t in order] for order in workload(groups)]):
        raise ValueError("unmatched protocol")
    for key in ("training","evaluation","nll-gains-global"):
        reference = read(folders[0],key)
        if any(read(f,key)!=reference for f in folders[1:]):
            raise ValueError("unmatched "+key)
    a = (folders[0]/"local.slie").read_bytes()
    digest = hashlib.sha256(a[:-32]).digest()
    if a[-32:]!=digest or any((f/"local.slie").read_bytes()!=a for f in folders[1:]):
        raise ValueError("different or damaged adapter")
    arms = []
    for f,p in zip(folders,plans,strict=True):
        if include_latency_rollback and batches and arms and (f/"failure.json").is_file():
            if (f/"traffic.json").exists() or read(f,"evidence")["evidence"]["digest"]!=digest.hex():
                raise ValueError("ambiguous failed release")
            result = latency_failure(read(f,"failure"),p["limit"],digest.hex())
        else:
            result = audit(f,p["limit"],digest.hex(),groups)
            if p["prefill"] is not None or p["pace"]:
                result["dispatch"] = check_dispatch(read(f,"traffic"),p["batch"],
                                                    p["prefill"],len(p["probes"]),p["at_dispatch"],p["pace"])
        arms.append(dict(batch=p["batch"],prefill=p["prefill"],at_dispatch=p["at_dispatch"],pace=p["pace"],**result))
    # Each pacing comparison must share the same unpaced dispatch policy.
    if batches:
        for i,p in enumerate(plans):
            if p["pace"] or "outcome" in arms[i]:
                continue
            ids = [i]+[j for j,q in enumerate(plans) if q["pace"] and "outcome" not in arms[j]
                       and dict(q,pace=0)==p]
            if len(ids)>1:
                matched = matched_clients([read(folders[j],"traffic")["clients"] for j in ids])
                for j,result in zip(ids,matched,strict=True):
                    arms[j]["same_route"] = result
    return dict(digest=digest.hex(),arms=arms)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",type=Path,nargs="+")
    parser.add_argument("--batches",action="store_true",help="compare limited runs, serial first")
    parser.add_argument("--include-latency-rollback",action="store_true",
                        help="report a stopped batch trial separately from completed trials")
    args = parser.parse_args()
    if len(args.folders)<2:
        parser.error("at least two runs required")
    print(json.dumps(compare(args.folders,batches=args.batches,
                             include_latency_rollback=args.include_latency_rollback),indent=2))
