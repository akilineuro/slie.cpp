"""CPU Q8 first-line retries against resubmission on identical prompts."""
import json
import os
from pathlib import Path
import sys

from stride_reuse import ARMS,ORDER,check,measure,mixed,plan,r,retries


def spec():
    check(os.environ.get("SLIE_THREADS")=="4","threads")
    inputs = plan()
    inputs["inputs"][__file__] = r.t.digest(__file__)
    return dict(seed=101,threads=4,q8=True,kv="fp32",prior=inputs)


def run(out):
    manifest = spec()
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(manifest))
    path = ARMS[manifest["seed"]]
    data = path.read_bytes()
    with r.c.Engine(r.MODEL,backend="cpu",q8=True,kv_format="fp32",slots=2048,concurrency=16) as engine:
        check(Path(engine._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library mismatch")
        slot = engine._stage(path,data[-32:].hex(),data[88:120].hex(),final_down=True)
        try:
            list(retries.first_lines(engine,[t[-1] for t in list(mixed.tasks())[:16]],width=16))
            for i,reuse in enumerate(ORDER):
                result = measure(engine,slot,reuse)
                (out/f"{i}.json").write_text(json.dumps(result))
                print(i,reuse,result["ns"]/1e9,result["processed"],flush=True)
        finally:
            check(engine._retire(slot),"retirement")


if __name__=="__main__":
    run(Path(sys.argv[1]))
