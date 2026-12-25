"""Recompute shared-prefix fit timing and request accounting from saved waves."""
import json
import math
from pathlib import Path
import sys


def audit(report,digest):
    if (len(digest)!=64 or len(bytes.fromhex(digest))!=32 or digest=="0"*64
            or report["version"]!="0"*64 or report["remaining"]!=64
            or report["peak_active"]!=24 or not report["reports"]):
        raise ValueError("invalid base or candidate")
    waves = 1  # frozen reference
    overlap = 0
    for r,samples in zip(report["reports"],report["samples"],strict=True):
        if (r["digest"]!=digest or r["threads"] not in (1,4)
                or type(r["excluded_waves"]) is not int or r["excluded_waves"]<1
                or len(samples["before"])!=16 or len(samples["after"])!=8
                or not samples["during"] or not 0<r["fit_seconds"]<math.inf):
            raise ValueError("invalid fit or controls")
        waves += r["excluded_waves"]
        for phase in ("before","during","after"):
            rows = samples[phase]
            waves += len(rows)
            elapsed = math.fsum(w["elapsed"] for w in rows)
            first,finish = [],[]
            for w in rows:
                if len(w["first"])!=24 or not 0<w["elapsed"]<math.inf:
                    raise ValueError("invalid wave")
                for a,b in zip(w["first"],w["finish"],strict=True):
                    if not 0<a<=b<=w["elapsed"]:
                        raise ValueError("invalid timing")
                    first.append(a)
                    finish.append(b)
            n = len(first)
            if phase=="during":
                if elapsed>r["fit_seconds"]:
                    raise ValueError("impossible overlap")
                overlap += n
            metrics = r[phase]
            if metrics["requests"]!=n or not math.isclose(metrics["requests_s"],n/elapsed):
                raise ValueError("incorrect throughput")
            for name,values in (("first",first),("finish",finish)):
                expected = sorted(values)[(95*n-1)//100]*1000
                if metrics[name+"_p95_ms"]!=expected:
                    raise ValueError("incorrect percentile")
    if waves*24!=report["all_requests"] or waves*24*64!=report["cache_hits"]:
        raise ValueError("incorrect traffic accounting")
    return dict(waves=waves,requests=waves*24,during=overlap)


if __name__=="__main__":
    saved,prior = (json.loads(Path(f).read_text()) for f in sys.argv[1:])
    print(json.dumps(audit(saved,prior["evidence"]["digest"])))
