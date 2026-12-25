"""Reconcile HTTP attempts with logical requests and score the original deadlines."""
from unittest.mock import patch

import audit_admission_http as admission
from retry_http import check, delay_ns, quota, LONG, usable
from rollout_http import due, p


def reconcile(data):
    attempts = data["attempts"]
    clients = data["clients"]
    check(data["retry"] or not attempts, "retries disabled")
    metrics = data["metrics"]
    refused = sum(row["status"] == 429 for row in clients)
    check(metrics["rejected"] == metrics["rejected_dispatch"] == refused + len(attempts),
          "attempt count mismatch")
    connections = dict(data["connections"])
    for key, record in attempts.items():
        i = int(key)
        check(str(i) == key and 0 <= i < len(clients), "unknown retry")
        check(record["status"] == 429 and record["error"] == {"error": dict(
            type="rate_limit_error", message="request queue full", param=None, code=None)},
            "wrong retry reason")
        origin, start, end, sent = record["upload"]
        check(origin == 0 and 0 <= sent <= record["elapsed"] and
              ((start is None and end is None) or
               (start is not None and end is not None and 0 <= start <= end <= sent)),
              "first upload clock")
        offset = record["retry"]
        check(offset >= record["elapsed"] + delay_ns(i), "early retry")
        origin, start, end, sent = connections[key]
        check(sent >= 0 and (start is None or start >= 0), "negative retry clock")
        # Keep the original send time and translate the final upload into its clock.
        connections[key] = [origin, *[t + offset if t is not None else None for t in (start, end, sent)]]
    for i, row in enumerate(clients):
        check(not data["retry"] or row["status"] != 429 or str(i) in attempts, "missing retry")
    # The existing admission audit expects final responses only.
    return dict(data, connections=connections,
                metrics=dict(metrics, rejected=refused, rejected_dispatch=refused))


def timely(i, row, plan):
    if row["status"] != 200:
        return False
    arrival = due(i, plan["rate"])
    budget = plan["long_ms" if quota(i) == LONG else "completion_ms"]
    return (row["chunks"][0][0] - arrival <= plan["first_ms"] * 1_000_000 and
            row["end"] - arrival <= budget * 1_000_000)


def deadlines(data, plan):
    rows = {}
    for i, row in enumerate(data["clients"]):
        long = quota(i) == LONG
        stats = rows.setdefault("long" if long else "short",
                                dict(offers=0, retried=0, recovered=0, admitted=0, timely=0, retry_timely=0))
        stats["offers"] += 1
        retried = str(i) in data["attempts"]
        stats["retried"] += retried
        if row["status"] != 200:
            continue
        good = timely(i, row, plan)
        stats["admitted"] += 1
        stats["recovered"] += retried
        stats["timely"] += good
        stats["retry_timely"] += retried and good
    return rows


def audit(ref, data, plan):
    logical = reconcile(data)
    with patch.object(admission, "quota", quota), patch.object(p, "usable", usable):
        verified = admission.audit(ref, logical, plan)
    return {**deadlines(data, plan), "http_429": data["metrics"]["rejected"],
            "both_2s": verified["both"], "first95": verified["first"],
            "outstanding": verified["outstanding"], "cycles": verified["verified_cycles"]}


def paired(base, retry, plan):
    """Describe matched offer outcomes without attributing individual causal effects."""
    check(not base["retry"] and retry["retry"], "wrong pair")
    counts = dict(retained=0, lost=0, gained_initial=0, gained_retry=0, neither=0)
    for i, (a, b) in enumerate(zip(base["clients"], retry["clients"], strict=True)):
        old, new = timely(i, a, plan), timely(i, b, plan)
        if old:
            key = "retained" if new else "lost"
        elif new:
            key = "gained_retry" if str(i) in retry["attempts"] else "gained_initial"
        else:
            key = "neither"
        counts[key] += 1
    return counts


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys
    import retry_http

    out = Path(sys.argv[1])
    retry_http.main("audit", out)
    plan = json.loads((out/"plan.json").read_text())
    for a, b in ((0, 1), (3, 2)):
        pair = [json.loads((out/f"{i}.json").read_text()) for i in (a, b)]
        print(a, b, paired(*pair, plan))
