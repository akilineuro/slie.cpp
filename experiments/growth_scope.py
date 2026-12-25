"""Post-study scope audit. No training, tuning or promotion."""
import json
from pathlib import Path
import sys

from experiments.ancestor_trial import HEADER
from experiments.profile_trial import MODEL
from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha

ROOT = Path("runs/slices-04/study")
PINS = {
    "original": "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32",
    "B": "37173d927b0c0663f43da76c3c781c2c6052974fab52b517415252ce9316d023",
}


def probes(spec):
    used = {answer[::-1] for key in ("B","B_new","B_wording") for _,answer in spec["panels"][key]}
    digits = [f"{i:02d}" for i in range(100)]
    cases = []
    for x in digits:
        if x in used or x == x[::-1]:
            continue
        for task in ("vek","copy"):
            cases.append((task,x,f"String operation\n{task}({x}) = ",x[::-1] if task=="vek" else x))
    if len(cases) != 156:
        raise ValueError("wrong fresh probe count")
    return cases


def measure(model, cases, mode):
    prefix = "" if mode == "plain" else HEADER
    public = prefix if mode == "cached" else ""
    expected = 64 if public else 0
    rows = []
    with Engine(model, slots=4096, concurrency=16, q8=True, public_prefix=public) as e:
        if e.stats()["resident"] != expected:
            raise ValueError("unexpected residency")
        for start in range(0,len(cases),16):
            batch = cases[start:start+16]
            active = {e.submit(prefix + p, 8): i for i,(_,_,p,_) in enumerate(batch)}
            streams = [[] for _ in batch]
            for _ in range(64):
                for event in e.tick():
                    if event.cached_tokens != expected:
                        raise ValueError("unexpected prefix reuse")
                    i = active[event.id]
                    streams[i].append((event.token,event.piece.hex(),event.finish))
                    if event.finish or b"\n" in event.piece:
                        if not event.finish and not e.cancel(event.id):
                            raise ValueError("cancel")
                        del active[event.id]
                if not active:
                    break
            if active:
                raise ValueError("stalled")
            rows.extend(streams)
    return rows


def main(role):
    path = MODEL if role == "original" else ROOT/"B.gguf"
    if sha(path) != PINS[role] or sha(ROOT/"design.json") != "2f7af67f02e42106abb1176193bae25c1bc12415aff2c5efed14ad0e3de39d2e":
        raise ValueError("source changed")
    cases = probes(json.loads((ROOT/"design.json").read_text()))
    data = {"model":PINS[role]}
    for mode in ("plain","cached","header"):
        streams = measure(path, cases, mode)
        if mode == "header":
            if streams != data["cached"]["streams"]:
                raise ValueError("cached output differs from full header")
            continue
        scores = []
        for (task,x,_,answer),stream in zip(cases,streams,strict=True):
            text = b"".join(bytes.fromhex(row[1]) for row in stream)
            line,sep,_ = text.partition(b"\n")
            complete = bool(sep) or stream[-1][-1] == "stop"
            scores.append((task,x,line.hex(),complete and line == answer.encode(),
                           complete and line == x[::-1].encode()))
        data[mode] = dict(scores=scores,streams=streams)
        for task in ("vek","copy"):
            group = [r for r in scores if r[0]==task]
            print(role,mode,task,len(group),sum(r[3] for r in group),sum(r[4] for r in group),flush=True)
    if sha(path) != PINS[role]:
        raise ValueError("source changed")
    with (ROOT/(role+"-scope.json")).open("x") as f:
        json.dump(data,f)


if __name__ == "__main__":
    main(sys.argv[1])
