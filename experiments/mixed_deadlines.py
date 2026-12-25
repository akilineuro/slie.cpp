"""Locate the first timestamp beyond each first-content deadline in audited traces."""
from collections import Counter
import json
from pathlib import Path
import sys

from rollout_http import check, due


def breakdown(data, rate):
    admitted = {key: start for key, start, *_ in data["requests"]}
    ready = {}
    for _, end, batch, _ in data["ticks"]:
        for key, *_ in batch:
            ready.setdefault(key, end)
    keys = set(range(len(data["clients"])))
    check(keys == admitted.keys() == ready.keys(), "missing request boundary")
    counts = Counter()
    for key, client in enumerate(data["clients"]):
        start = due(key, rate)
        times = (start, client["sent"], admitted[key], ready[key], client["chunks"][0][0])
        check(times == tuple(sorted(times)), "out of order")
        stages = ("client", "admission", "native", "delivery")
        where = next((stage for stage, t in zip(stages, times[1:], strict=True)
                      if t - start > 500_000_000), "on_time")
        counts[where] += 1
    return dict(counts)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    plan = json.loads((root / "plan.json").read_text())
    for i, arm in enumerate(plan["order"]):
        data = json.loads((root / f"{i}.json").read_text())
        check(data["build"] == arm and len(data["clients"]) == plan["total"], "wrong trial")
        print(i, arm, breakdown(data, plan["rate"]))
