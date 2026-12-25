"""Offline range failure experiment. Stage in isolated local engines only."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.chat_mixed import SYSTEM, Engine, chat_prompt, correct, payload

TRAIN = (5,6,15)
REPLAY = (0,4)
ROOT = "0"*64


def cases():
    return [(i,n,hit) for n in (8,7,9) for i in range(32 if n==8 else 16)
            for hit in ((True,False) if n==8 and i<16 else (True,))]


def prompt(i,n=8,hit=True):
    messages = payload(i,hit)["messages"]
    messages[1]["content"] = f"list(range({i}, {i+n}))"
    return chat_prompt(messages)


def verified_witnesses(report):
    ref = {(r["case"],r["hit"]):r for r in report["reference"]}
    for i in TRAIN+REPLAY:
        r = ref[i,True]
        expected = str(list(range(i,i+8)))
        if r["finish"]!="stop" or correct(i,r["text"]) != (i in REPLAY):
            raise ValueError("unexpected reference decision")
        if i in TRAIN and r["text"]!=expected[:-1]+f", {i+8}]":
            raise ValueError("expected a single extra element")
        if i in REPLAY and r["text"]!=expected:
            raise ValueError("noncanonical replay")
    return ref


def training_data(a):
    texts = [prompt(i)+str(list(range(i,i+8))) for i in TRAIN+REPLAY]
    encoded = subprocess.check_output([a.build/"slie","tokenize-batch",a.model,"--special"],
        input="".join(t.encode().hex()+"\n" for t in texts).encode())
    tokens = [list(map(int,line.split())) for line in encoded.splitlines()]
    if len(tokens)!=5 or len({t[-1] for t in tokens})!=1:
        raise ValueError("inconsistent bracket tokens")
    def line(t,count):
        return " ".join(map(str,[len(t)-count,*t]))+"\n"
    # Guard preceding digits and commas, and two correct endpoint decisions.
    return ("".join(line(t,1) for t in tokens[:3])+
            "".join(line(t[:-1],12) for t in tokens[:3])+
            "".join(line(t,12) for t in tokens[3:])).encode()


def validate_fit(stats):
    if (stats["margin_target"]!="60" or stats["positive_margin"]!="1" or stats["dual_precision"]!="1"
            or stats["parent_id"]!=ROOT or stats["targets"]!="6" or stats["protected_targets"]!="120"
            or stats["guarded_targets"]!="116" or not 0<=float(stats["max_protected_logit_drift"])<=1e-5
            or not .99999<=float(stats["min_guard_margin"])<math.inf
            or not 0<=float(stats["training_nll"])<float(stats["initial_nll"])<math.inf):
        raise ValueError(stats)

def fit(a):
    data = training_data(a)
    (a.out/"input.txt").write_bytes(data)
    raw = subprocess.check_output([a.build/"slie-fit",a.model,a.out/"candidate.slie",
        "--positive-margin","--dual-precision","--protect-last","5","--guard-replay"],input=data)
    stats = dict(line.split("\t") for line in raw.decode().splitlines())
    validate_fit(stats)
    (a.out/"fit.json").write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)
    return stats["adapter_id"]


def evaluate(engine,version,tests,*,max_tokens=48,watch=()):
    jobs = {engine._submit(version,prompt(*c),max_tokens,special=True):c for c in tests}
    buffers = {k:b"" for k in jobs}
    done = {}
    traces = {k:[] for k in jobs} if watch else None
    while jobs:
        for event in (engine.tick(watch=watch) if watch else engine.tick()):
            key = event.id
            if watch:
                if (event.generated!=len(traces[key])+1 or len(event.logits)!=len(watch)
                        or not all(map(math.isfinite,event.logits))):
                    raise RuntimeError("bad range trace")
                traces[key].append((event.token,event.logits))
            buffers[key] += event.piece
            if event.finish:
                i,n,hit = jobs.pop(key)
                if event.cached_tokens != (64 if hit else 0):
                    raise RuntimeError("wrong cache route")
                text = buffers[key].decode()
                done[i,n,hit] = dict(start=i,length=n,hit=hit,text=text,finish=event.finish,
                                    ok=event.finish=="stop" and correct(i,text,n))
                if watch:
                    done[i,n,hit]["trace"] = traces[key]
    return [done[c] for c in tests]


def protocol():
    return dict(train=list(TRAIN),replay=list(REPLAY),tests=[list(c) for c in cases()],
        rule="no lost prior successes, correct all training witnesses and net gains on new starts and lengths")


def main(a):
    from experiments.audit_ranges import audit_stream
    audit_stream([json.loads(line) for line in a.source.read_text().splitlines()])
    a.out.mkdir(parents=True)
    tests = cases()
    (a.out/"protocol.json").write_text(json.dumps(protocol()))
    digest = fit(a)
    prefix = chat_prompt([dict(role="system",content=SYSTEM)],generation=False)
    for backend in ("metal","cpu"):
        with Engine(a.model,backend=backend,kv_format="bf16" if backend=="metal" else "fp32",
                    public_prefix=prefix,public_prefix_special=True,slots=4096,concurrency=16) as engine:
            version = engine._stage(a.out/"candidate.slie",digest,ROOT)
            for label,v in (("base",0),("candidate",version)):
                rows = evaluate(engine,v,tests)
                (a.out/f"{backend}-{label}.json").write_text(json.dumps(rows))
                print(backend,label,sum(r["ok"] for r in rows),flush=True)
            if not engine._retire(version):
                raise RuntimeError("adapter did not retire")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    main(parser.parse_args())
