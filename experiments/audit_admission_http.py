"""Account for every offered request, then replay accepted streams against their original tasks."""
from unittest.mock import patch

import audit_rollout_http as strict
from rollout_http import check, due, quota, p


def account(data, plan):
    clients = data["clients"]
    total, rate = plan["total"], plan["rate"]
    check(len(clients) == len(data["connections"]) == total, "incomplete offers")
    starts = {i: start for i, start, *_ in data["requests"]}
    check(len(starts) == len(data["requests"]), "duplicate native admission")
    accepted = []
    first_ok = complete_ok = both = queued = 0
    waits, refusals, boundaries = [], [], []
    for i, row in enumerate(clients):
        arrival = due(i, rate)
        origin, begin, end, uploaded = data["connections"][str(i)]
        check(origin == 0 and (begin is None) == (end is None), "connection trace")
        check(arrival <= row["sent"] <= row["sent"] + uploaded <= row["end"], "offer clock")
        if begin is not None:
            check(0 <= begin <= end <= uploaded, "connection queue clock")
            queued += 1
        waits.append(0 if begin is None else end-begin)
        boundaries.extend(((arrival, 1), (row["end"], -1)))
        if row["status"] == 429:
            check(i not in starts and set(row) == {"sent", "status", "error", "end"} and
                  row["error"] == {"error": dict(type="rate_limit_error", message="request queue full",
                                                param=None, code=None)}, "invalid refusal")
            refusals.append(row["end"]-arrival)
            continue
        check(row["status"] == 200 and i in starts and
              row["sent"] + uploaded <= starts[i] <= row["chunks"][0][0] <= row["end"], "missing admission")
        accepted.append(i)
        first = row["chunks"][0][0] - arrival <= plan["first_ms"] * 1_000_000
        complete = row["end"] - arrival <= plan["completion_ms"] * 1_000_000
        first_ok += first
        complete_ok += complete
        both += first and complete
    metrics = data["metrics"]
    check(accepted and set(accepted) == starts.keys() and len(accepted) == metrics["accepted"] and
          metrics["rejected"] == metrics["rejected_dispatch"] == len(refusals) and
          all(metrics[k] == 0 for k in ("rejected_other", "rejected_queue", "rejected_pending")),
          "refusal accounting")
    live = peak = 0
    for _, delta in sorted(boundaries):
        live += delta
        peak = max(peak, live)
    checkpoints = [sum(due(i, rate) <= t < c["end"] for i, c in enumerate(clients))
                   for t in (due(j, rate) for j in (total//4-1, total//2-1, 3*total//4-1, total-1))]
    return accepted, dict(offered=total, accepted=len(accepted), refused=len(refusals),
                          first_ok=first_ok, complete_ok=complete_ok, both=both,
                          refusal95_ms=round(strict.p95(refusals)/1e6, 2) if refusals else None,
                          queued=queued, wait95_ms=round(strict.p95(waits)/1e6, 2),
                          outstanding=checkpoints, peak_outstanding=peak)


def audit(ref, data, plan):
    accepted, stats = account(data, plan)
    # The strict verifier consumes contiguous IDs. Preserve original task selection,
    # token quotas and arrival times even when refusals leave gaps in the IDs.
    index = {original: rank for rank, original in enumerate(accepted)}
    ids = p.usable(ref["base"], ref["adapted"])
    targets = [ids[i % len(ids)] for i in accepted]
    subset = dict(data, clients=[data["clients"][i] for i in accepted],
                  requests=[[index[i], *rest] for i, *rest in data["requests"]],
                  ticks=[[a, b, [[index[i], *rest] for i, *rest in batch], state]
                         for a, b, batch, state in data["ticks"]],
                  metrics=dict(data["metrics"], rejected=0, rejected_dispatch=0))
    with (patch.object(strict, "TOTAL", len(accepted)), patch.object(strict, "RATE", plan["rate"]),
          patch.object(strict, "quota", lambda j: quota(accepted[j])),
          patch.object(strict, "due", lambda j, rate: due(accepted[j], rate)),
          patch.object(strict.p, "usable", return_value=targets)):
        verified = strict.audit(ref, subset)
    check(verified["peak"] <= data["cap"] and verified["late"] + stats["first_ok"] == len(accepted),
          "limit or deadline mismatch")
    return {**stats, **verified}
