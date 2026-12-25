"""Reconcile trainer timestamps with complete 24-client waves. Exclude straddlers by phase."""
import json
from math import ceil, fsum, isfinite

PHASES = ("setup","cpu_capture","metal_setup","metal_targets","metal_replay",
          "optimization","save_verify","end")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def metrics(rows):
    if not rows:
        return {"requests":0}
    def tail(name):
        times = sorted(t for row in rows for t in row[name])
        return round(1000*times[ceil(.95*len(times))-1],2)
    n = 24*len(rows)
    return dict(requests=n, first_ms=tail("first"), finish_ms=tail("finish"),
                requests_s=round(n/fsum(row["elapsed"] for row in rows),2))


def analyze(data, reference, threads):
    rows = data["waves"]
    require(len(rows) >= 26 and data["peak"] == 24 and data["hits"] == (len(rows)+1)*24*64
            and data["remaining"] == 64 and data["version"] == "0"*64, "service totals")
    require(data["identical"] is True and threads in (1,4) and data["threads"] == threads,
            "artifact or thread budget")
    info = data["info"]
    # Older offline artifacts omit the new timed-only work counters. For
    # the original immediate and paced jobs derive the expected default reuse.
    if "prefix_tokens_warmed" in info and "prefix_tokens_warmed" not in reference:
        formats = {fmt for fmt in ("int4","int8","bf16","fp32")
                   if int(reference.get(f"metal_{fmt}_rows",0)) > 0}
        target = reference.get("target_kv")
        require(formats and target in ("int4","int8","bf16","fp32"), "missing formats")
        shared = int(reference.get("shared_prefix",0))//64*64
        reference = dict(reference, prefix_tokens_warmed=str(shared*len(formats | {target})),
                         prefix_tokens_saved=str(shared if target in formats else 0))
    require({k:v for k,v in info.items() if not k.startswith("phase_")} == reference, "fit mismatch")
    require({k for k in info if k.startswith("phase_")} == {f"phase_{p}_ns" for p in PHASES},
            "phase coverage")
    times = [int(info[f"phase_{p}_ns"]) for p in PHASES]
    require(data["start"] <= times[0] < times[-1] <= data["stop"] and
            all(a <= b for a,b in zip(times,times[1:])), "trainer clock")
    require(rows[16]["begin"] <= data["start"] < rows[16]["end"] and
            rows[-9]["end"] <= data["stop"] <= rows[-8]["begin"], "boundary waves")
    last = 0
    for row in rows:
        start, end = row["begin"],row["end"]
        require(type(start) is int and type(end) is int and last <= start < end, "wave clock")
        last = end
        elapsed = row["elapsed"]
        require(isfinite(elapsed) and 0 < elapsed <= (end-start)*1e-9+.000002
                and len(row["first"]) == len(row["finish"]) == 24 and
                all(0 < a <= b <= elapsed for a,b in zip(row["first"],row["finish"])), "latency")
    inside = [row for row in rows if times[0] <= row["begin"] and row["end"] <= times[-1]]
    require(inside, "no overlap")
    phases = {}
    for name,a,b in zip(PHASES[:-1],times[:-1],times[1:],strict=True):
        group = [row for row in inside if a <= row["begin"] and row["end"] <= b]
        phases[name] = dict(seconds=round((b-a)*1e-9,4), **metrics(group))
    # Include waves straddling the switch from targets to replay. Also
    # report every group touching either stage to expose selection effects.
    left,right = times[PHASES.index("metal_targets")],times[PHASES.index("optimization")]
    gpu = [row for row in rows if left <= row["begin"] and row["end"] <= right]
    touching = [row for row in rows if row["end"] > left and row["begin"] < right]
    cross = len(inside)*24-sum(v["requests"] for v in phases.values())
    return dict(threads=threads, total=(len(rows)+1)*24, seconds=round((times[-1]-times[0])*1e-9,4),
                before=metrics(rows[:16]), during=metrics(inside), after=metrics(rows[-8:]),
                phase_crossing=cross, phases=phases, metal_capture=metrics(gpu),
                metal_touching=metrics(touching))


if __name__ == "__main__":
    from phase_traffic import DEST, ROOT, inputs, r
    import sys
    manifest = inputs()
    for value in sys.argv[1:]:
        require(value in ("1","4"), "budget")
        saved = r.read(DEST / f"traffic-{value}.json")
        require(manifest == saved["inputs"], "inputs")
        print(json.dumps(analyze(saved["data"],r.read(ROOT / "2.json")["info"],int(value))))
