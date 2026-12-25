"""Validate both release trials and compare native latency over equal traffic."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.probe_spacing import BASE, INTERVAL, MIXED_MS, TIMEOUT_MS, TOTAL, WIDTH
from experiments.scoped_release import FRESH, banks
from experiments.http_load import quantiles


def read(folder,key):
    return json.loads((folder/(key+".json")).read_text())


def finite(value):
    return type(value) in (int,float) and math.isfinite(value) and value>=0


def workload(mixed):
    groups = banks(FRESH)
    tasks = groups["fit"][:8]
    if mixed:
        tasks = [t for pair in zip(tasks,groups["fit_controls"][:8],strict=True) for t in pair]
    return tasks


def validate(data,spacing,*,mixed=False):
    rows = sorted(data["clients"],key=lambda r:r["i"])
    names = [t.name for t in workload(mixed)]
    stats = data["stats"]
    starts = data["starts"]
    fault,rollback,suite = data["fault_ms"],data["rollback"],data["suite_ms"]
    if (stats["version"]!=BASE or stats["quality_passed"]!=1 or stats["quality_failed"]!=1
            or stats["rollbacks"]!=1 or any(stats[k] for k in
              ("active","queued","quality_pending","resident","reserved"))
            or data["audit"][-1][3]!="quality-mismatch"):
        raise ValueError("rollback missing")
    if (len(rows)!=TOTAL or not all(finite(v) for v in (suite,fault,rollback["ms"]))
            or not suite<fault<=rollback["ms"]<suite+TIMEOUT_MS
            or not INTERVAL<=rollback["admitted"]<TOTAL or not 0<rollback["pinned"]<=WIDTH):
        raise ValueError("incomplete fault timeline")
    if (len(starts)!=9 or starts[0]["ms"]<suite or starts[-1]["ms"]>=fault
            or (not mixed and starts[0]["ms"]!=suite)
            or any(r["index"]!=i or not finite(r["ms"]) or type(r["tick"])!=int
                   for i,r in enumerate(starts))
            or any(a["ms"]>=b["ms"] or a["tick"]+6+spacing>b["tick"]
                   for a,b in zip(starts,starts[1:]))):
        raise ValueError("invalid probe order or spacing")
    for i,r in enumerate(rows):
        times = r["times"]
        before = i<rollback["admitted"]
        eligible = not mixed or i%2==0
        if (r["i"]!=i or r["name"]!=names[i%len(names)] or len(times)!=6
                or not all(map(finite,[r["began"],*times])) or r["began"]>=times[0]
                or any(a>=b for a,b in zip(times,times[1:]))
                or r["version"] is not (before and eligible)
                or before != (r["began"]<rollback["ms"])):
            raise ValueError("invalid client trace")
    pinned = [r for r in rows if r["began"]<rollback["ms"]<r["times"][-1]]
    if len(pinned)!=rollback["pinned"] or not any(r["version"] for r in pinned):
        raise ValueError("incorrect coverage at transition")
    completed = sum(r["version"] and r["times"][-1]<=suite for r in rows)
    if mixed:
        # Timer is armed on promotion, just before the experiment clock starts.
        if suite < MIXED_MS-10 or completed>=INTERVAL or not any(
                r["i"]>=rollback["admitted"] and r["i"]%2==0 for r in rows):
            raise ValueError("missing timed or fallback coverage")
    elif not INTERVAL<=completed<INTERVAL+WIDTH:
        raise ValueError("incorrect completion trigger")
    return rows


def latencies(rows):
    return dict(first=quantiles([(r["times"][0]-r["began"])/1000 for r in rows]),
                completion=quantiles([(r["times"][-1]-r["began"])/1000 for r in rows]),
                worst_gap=quantiles([max(b-a for a,b in zip(r["times"],r["times"][1:]))/1000
                                     for r in rows]))


def compare(folders):
    plans = [read(f,"protocol") for f in folders]
    mixed = "quality_interval_ms" in plans[0]
    order = (2,0) if mixed else (0,2)
    if mixed and (plans[0]["quality_interval_ms"]!=MIXED_MS or
                  plans[0]["public"]!=[t.prompt for t in workload(True)]):
        raise ValueError("wrong timed workload")
    if (plans[0]["interval"]!=INTERVAL or plans[0]["timeout_ms"]!=TIMEOUT_MS
            or plans[0]["spacing"]!=order[0] or dict(plans[0],spacing=order[1])!=plans[1]):
        raise ValueError("unmatched workload")
    for name in ("training","evaluation","nll-gains-global"):
        if read(folders[0],name)!=read(folders[1],name):
            raise ValueError("unmatched "+name)
    blobs = [(f/"local.slie").read_bytes() for f in folders]
    digest = hashlib.sha256(blobs[0][:-32]).digest()
    if blobs[0]!=blobs[1] or blobs[0][-32:]!=digest:
        raise ValueError("different or damaged adapter")
    traffic = [read(f,"traffic") for f in folders]
    cohorts = [validate(data,plan["spacing"],mixed=mixed) for data,plan in zip(traffic,plans,strict=True)]
    ids = [i for i,(a,b) in enumerate(zip(*cohorts,strict=True))
           if a["version"] and b["version"] and
           all(r["began"]>=d["suite_ms"] for r,d in zip((a,b),traffic,strict=True))]
    if not ids:
        raise ValueError("missing shared monitored requests")
    report = dict(digest=digest.hex(),matched=len(ids),arms=[])
    for rows,data,f in zip(cohorts,traffic,folders,strict=True):
        if read(f,"evidence")["evidence"]["digest"]!=digest.hex():
            raise ValueError("different evidence")
        report["arms"].append(dict(all_ms=latencies(rows),matched_ms=latencies([rows[i] for i in ids]),
            suite_to_rollback_ms=data["rollback"]["ms"]-data["suite_ms"],
            fault_to_rollback_ms=data["rollback"]["ms"]-data["fault_ms"],
            pinned=data["rollback"]["pinned"],admitted=data["rollback"]["admitted"],
            probes=[r["tick"] for r in data["starts"]]))
        if mixed:
            controls = [r for r in rows if r["i"]%2]
            exposed = [r for r in rows if r["version"]]
            roll = data["rollback"]["ms"]
            report["arms"][-1].update(
                spacing=order[len(report["arms"])-1],timer_ms=data["suite_ms"],
                armed_to_rollback_ms=roll,adapter_admissions=len(exposed),
                before_suite=sum(r["began"]<data["suite_ms"] for r in exposed),
                pinned_adapter=sum(r["times"][-1]>roll for r in exposed),
                last_adapter_completion_ms=max(r["times"][-1] for r in exposed),
                controls_ms=latencies(controls))
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",type=Path,nargs=2)
    print(json.dumps(compare(parser.parse_args().folders),indent=2))
