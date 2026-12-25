"""Paired Metal KV precision trial with a fixed final-down adapter."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

from long_retry import ARMS, WATCH, check, events, mixed, r

LIMIT = 32
PREFIX = 2048


def tasks():
    for step, ordinal in [(3,"third"), (5,"fifth"), (7,"seventh"), (9,"ninth")]:
        for mode, action in [("head","Keep the first"), ("tail","Keep the last"),
                             ("drop","Remove the first"), ("clip","Remove the last")]:
            for left,right in [("records","count"),("items","m"),("arr","k")]:
                prompt = (f"def sample_batch({left}, {right}):\n"
                          f"    # {action} {right} entries of {left}. From what remains, select every "
                          f"{ordinal} entry beginning at index zero.\n"
                          f"    # Use a list slice. Assume 0 <= {right} <= len({left}).\n    return")
                yield [mode,step,left,right,prompt]


def plan():
    check(os.environ["SLIE_THREADS"]=="4","threads")
    bank = list(tasks())
    stems = [t[-1] for t in bank]
    check(len(set(stems))==48 and not set(stems).intersection(t[-1] for t in mixed.tasks()),"bank")
    prefix = "".join(f"# Catalog field {i} has integer value {i%17}.\n" for i in range(145))+"# End"
    pad = PREFIX-len(r.encode([prefix+"\n"])[0])
    check(0<=pad<400,str(pad))
    prefix += " item"*pad+"\n"
    head,*rows = r.encode([prefix]+[prefix+s for s in stems])
    check(len(head)==PREFIX and all(row[:PREFIX]==head and PREFIX<len(row)<=PREFIX+96
                                    for row in rows) and len(rows)==48,"prefix")
    paths = [__file__,sys.modules["long_retry"].__file__,r.MODEL,ARMS[101],
             os.environ["SLIE_LIBRARY"],r.c.__file__,r.BUILD/"slie"]
    return dict(prefix=prefix,tasks=bank,lengths=list(map(len,rows)),formats=["int4","fp32","int8"],
                watch=WATCH,limit=LIMIT,inputs={str(p):r.t.digest(p) for p in paths})


def collect(out):
    spec = plan()
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    path = ARMS[101]
    data = path.read_bytes()
    for fmt in spec["formats"]:
        bank = []
        with r.c.Engine(r.MODEL,backend="metal",slots=PREFIX+128,concurrency=1,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            slot = e._stage(path,data[-32:].hex(),data[88:120].hex(),final_down=True)
            try:
                for task in spec["tasks"]:
                    prompt = spec["prefix"]+task[-1]
                    start = perf_counter_ns()
                    rows = events(e,e._submit(slot,prompt,LIMIT),LIMIT)
                    elapsed = perf_counter_ns()-start
                    stats = e.stats()
                    check(stats["resident"]==stats["reserved"]==PREFIX and not stats["active"],"drain")
                    bank.append(dict(rows=rows,ns=elapsed))
            finally:
                check(e._retire(slot),"retire")
        (out/f"{fmt}.json").write_text(json.dumps(bank,allow_nan=False))
        print(fmt,len(bank),flush=True)


if __name__=="__main__":
    collect(Path(sys.argv[1]))
