"""Compare alternating before/after local disconnect experiments."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def compare(backend, runs):
    samples = {"before":[], "after":[]}
    fields = ("cleanup_ms","first_ms","last_ms","offered_to_last_ms")
    settings = None
    for label,run in zip(("before","after","after","before"),runs,strict=True):
        counts = tuple(run[k] for k in ("active","waiting","survivors"))
        rows = run["samples"]
        current = counts,len(rows),run["digest"]
        if (run["backend"]!=backend or not rows or len(run["digest"])!=64
                or any(type(n)!=int or n<1 for n in counts)
                or any(c not in "0123456789abcdef" for c in run["digest"])
                or (settings is not None and settings!=current)):
            raise ValueError("workload or survivor mismatch")
        settings = current
        for row in rows:
            if (any(type(row[k]) not in (int,float) or not 0<row[k]<math.inf for k in fields)
                    or not row["first_ms"]<=row["last_ms"]<=row["offered_to_last_ms"]):
                raise ValueError("invalid latency")
        if run["median"]!={k:median(row[k] for row in rows) for k in fields}:
            raise ValueError("incorrect reported median")
        samples[label].extend(rows)
    return dict(backend=backend, active=counts[0], waiting=counts[1], survivors=counts[2],
                bursts_per_arm=len(samples["before"]), digest=settings[-1],
                medians={label:{k:median(row[k] for row in data) for k in fields}
                         for label,data in samples.items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    a = parser.parse_args()
    for backend in ("cpu","metal"):
        reports = [json.loads((a.directory/f"{backend}-{suffix}.json").read_text())
                   for suffix in ("old1","new1","new2","old2")]
        print(json.dumps(compare(backend,reports)))
