"""Second offline trial. Protect lost answers and repair whole witnessed lists."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_repair as r
from experiments.audit_ranges import audit

FIXED = ((0,8),(4,8),(7,9),(8,9))


def fresh():
    return [(i,n,True) for n in (6,10) for i in range(16)] + [(i,8,True) for i in range(32,48)]


def design():
    return dict(training=list(r.TRAIN),protected=[list(x) for x in FIXED],
                fresh=[list(x) for x in fresh()],history=r.protocol(),
                gate="retain the union of previous successes per backend, repair all three witnesses, "
                     "lose no new successes and gain on both new starts and new lengths")


def encode(a):
    inputs = []
    for i,n in [(i,8) for i in r.TRAIN]+list(FIXED):
        inputs.extend([r.prompt(i,n),str(list(range(i,i+n)))+"<|im_end|>"])
    data = "".join(t.encode().hex()+"\n" for t in inputs).encode()
    encoded = subprocess.check_output([a.build/"slie","tokenize-batch",a.model,"--special"],input=data)
    rows = encoded.decode().splitlines()
    if len(rows)!=len(inputs):
        raise ValueError("tokenization loss")
    return "".join(f"{len(x.split())} {x} {y}\n" for x,y in zip(rows[::2],rows[1::2],strict=True)).encode()


def run(a):
    previous = audit(a)
    losses = {tuple(case) for report in previous["reports"].values()
              for group in report["groups"].values() for case in group["lost"]}
    if losses!={(7,9,True),(8,9,True)}:
        raise ValueError("unexpected earlier regressions")
    a.dest.mkdir(parents=True)
    (a.dest/"design.json").write_text(json.dumps(design()))
    data = encode(a)
    (a.dest/"input.txt").write_bytes(data)
    path = a.dest/"candidate.slie"
    raw = subprocess.check_output([a.build/"slie-fit",a.model,path,"--sequence-margin",
        "--dual-precision","--protect-last","4"],input=data)
    stats = dict(line.split("\t") for line in raw.decode().splitlines())
    print(stats,flush=True)
    (a.dest/"fit.json").write_text(json.dumps(stats))
    if (float(stats["max_protected_logit_drift"])!=0 or
            not 0<=float(stats["training_nll"])<float(stats["initial_nll"])):
        raise ValueError("fit did not pass")
    prefix = r.chat_prompt([dict(role="system",content=r.SYSTEM)],generation=False)
    for backend in ("metal","cpu"):
        with r.Engine(a.model,backend=backend,kv_format="bf16" if backend=="metal" else "fp32",
                      public_prefix=prefix,public_prefix_special=True,slots=4096,concurrency=16) as engine:
            version = engine._stage(path,stats["adapter_id"],r.ROOT)
            for label,v,cases in [("history",version,r.cases()),("base",0,fresh()),("candidate",version,fresh())]:
                rows = r.evaluate(engine,v,cases)
                (a.dest/f"{backend}-{label}.json").write_text(json.dumps(rows))
                print(backend,label,sum(row["ok"] for row in rows),flush=True)
            if not engine._retire(version):
                raise RuntimeError("adapter did not retire")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    run(parser.parse_args())
