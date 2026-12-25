"""Audit matched slie-bench and metal_prompts.py logs from two alternating builds."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def summarize(root):
    samples = {"base":[],"new":[]}
    bursts = {"base":[],"new":[]}
    tokens = None
    seen = set()
    for name in ("base1","new1","new2","base2"):
        arm = name[:-1]
        with (root/(name+".bench")).open() as f:
            runs = list(csv.DictReader(f))
        block = [json.loads(line) for line in (root/(name+".burst")).read_text().splitlines()]
        if len(runs)!=5 or len(block)!=4:
            raise ValueError("incomplete measurements")
        for records in (runs,block):
            key = json.dumps(records,sort_keys=True)
            if key in seen:
                raise ValueError("duplicate measurement log")
            seen.add(key)
        for i,row in enumerate(runs,1):
            if int(row["run"])!=i:
                raise ValueError("run order")
            for phase,n in (("prompt",256),("decode",64)):
                ms,tps = (float(row[phase+suffix]) for suffix in ("_ms","_tps"))
                if (int(row[phase+"_tokens"])!=n or not 0<ms<math.inf or not 0<tps<math.inf
                        or not math.isclose(ms*tps,n*1000,rel_tol=2e-5)):
                    raise ValueError("incorrect throughput")
            samples[arm].append(row)
        for i,row in enumerate(block):
            if tokens is None:
                tokens = row["tokens"]
                if len(tokens)!=24 or any(len(seq)!=4 or any(type(t)!=int or t<0 for t in seq)
                                          for seq in tokens):
                    raise ValueError("unexpected burst dimensions")
            if row["tokens"]!=tokens or row["trial"]!=i or row["kv"]!="bf16":
                raise ValueError("changed burst")
            t = row["ticks"]
            if (len(t)!=6 or any(not 0<a<b<math.inf for a,b in zip(t,t[1:]))
                    or row["first_ms"]!=t[2] or row["total_ms"]!=t[-1]):
                raise ValueError("invalid burst clock")
            if i:
                bursts[arm].append(row)
    return {arm:{key:median(float(r[key]) for r in source[arm])
                 for source,fields in ((samples,("prompt_tps","decode_tps")),
                                       (bursts,("first_ms","total_ms")))
                 for key in fields} for arm in samples}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    print(json.dumps(summarize(parser.parse_args().directory),indent=2))
