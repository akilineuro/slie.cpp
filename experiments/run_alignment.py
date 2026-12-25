"""Train only on reproduced failures and fixed replay. Never stage on a live service."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine
from slie_cpp.deployment import BASE
if __package__:
    from .alignment import SPLITS, LIMIT, EPOCHS, POLICY, check, protocol
else:
    from alignment import SPLITS, LIMIT, EPOCHS, POLICY, check, protocol


def save(path,value):
    with path.open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)


def generate(engine,slot,tasks,verify=check,*,trace=None):
    pending = {engine._submit(slot,t.prompt,LIMIT):t for t in tasks}
    pieces = {t.name:bytearray() for t in tasks}
    results = {}
    for _ in range(512):
        if not pending:
            return results
        for ev in engine.tick():
            t = pending[ev.id]
            if trace is not None:
                trace.setdefault(t.name,[]).append([ev.token,ev.piece.hex(),ev.finish])
            buf = pieces[t.name]
            buf.extend(ev.piece)
            if b"\n" in buf or ev.finish:
                if not ev.finish and not engine.cancel(ev.id):
                    raise RuntimeError("cancellation failed")
                line = bytes(buf).split(b"\n",1)[0].decode(errors="replace")
                ended = b"\n" in buf or ev.finish=="stop"
                results[t.name] = dict(line=line,ended=ended,tokens=ev.generated,
                                       ok=ended and verify(t,line))
                del pending[ev.id]
    raise RuntimeError("generation stalled")


def compare(base,other):
    report,failures = {},[]
    for split,tasks in SPLITS.items():
        wins,losses,gains = [],[],[]
        for t in tasks:
            a,b = base[t.name],other[t.name]
            for row in (a,b):
                if (type(row["ended"]) is not bool or type(row["tokens"]) is not int
                        or not 1<=row["tokens"]<=LIMIT or not isinstance(row["line"],str)
                        or row["ok"] is not (row["ended"] and check(t,row["line"]))
                        or type(row["nll"]) not in (int,float) or not math.isfinite(row["nll"])
                        or row["nll"]<0):
                    raise ValueError("invalid measurement")
            if a["ok"] and not b["ok"]:
                losses.append(t.name)
            if not a["ok"] and b["ok"]:
                wins.append(t.name)
            gains.append(a["nll"]-b["nll"])
        gain = statistics.fmean(gains)
        report[split] = dict(count=len(tasks),base=sum(base[t.name]["ok"] for t in tasks),
                             wins=wins,losses=losses,mean_nll_gain=gain)
        if len(losses)>POLICY["max_losses"]:
            failures.append(split+" lost answers")
        if split=="train" and (len(wins)<POLICY["min_repairs"]
                or len(tasks)-report[split]["base"]<POLICY["min_train_failures"]):
            failures.append("insufficient repairs")
        if split in ("primary","confirmation"):
            if len(wins)-len(losses)<POLICY["min_net_gain"] or gain<POLICY["min_mean_nll_gain"]:
                failures.append(split+" insufficient gain")
        elif split in ("retention","confirm_retention","replay") and gain < -POLICY["max_retention_nll_increase"]:
            failures.append(split+" likelihood regression")
    return dict(summary=report,failures=failures)


def run(model,build,out,newline=False):
    cli = build/"slie"
    start = time.monotonic()
    manifest = protocol()
    with model.open("rb") as f:
        manifest["model_sha256"] = hashlib.file_digest(f,"sha256").hexdigest()
    if newline:
        manifest["fit_suffix"] = "\n"
    save(out/"protocol.json",manifest)
    tasks = sum(SPLITS.values(),[])
    def encode(text):
        return list(map(int,subprocess.check_output([cli,"tokenize",model,text],timeout=60).split()))
    ids,training = {},{}
    for t in tasks:
        prefix,full = encode(t.prompt),encode(t.prompt+t.answer)
        if not prefix or full[:len(prefix)]!=prefix or not 1<len(full)-len(prefix)<LIMIT:
            raise ValueError("token boundary "+t.name)
        ids[t.name] = [len(prefix),*full]
        if t in SPLITS["train"]+SPLITS["replay"]:
            train_ids = encode(t.prompt+t.answer+"\n") if newline else full
            if newline and (train_ids[:-1]!=full or len(train_ids)!=len(full)+1):
                raise ValueError("unstable newline boundary")
            training[t.name] = [len(prefix),*train_ids]
    save(out/"ids.json",ids)
    if newline:
        save(out/"training-ids.json",training)
    with Engine(model,concurrency=16,q8=True) as engine:
        base = generate(engine,0,tasks)
        failed = [t for t in SPLITS["train"] if not base[t.name]["ok"]]
        if failed and generate(engine,0,failed[::-1])!={t.name:base[t.name] for t in failed}:
            raise ValueError("unstable failures")
        save(out/"base-generation.json",base)
        print("reproduced",len(failed),[t.name for t in failed],flush=True)
        if len(failed)<POLICY["min_train_failures"]:
            raise ValueError("insufficient verified failures")
        replay = SPLITS["replay"]
        lines = "".join(" ".join(map(str,training[t.name]))+"\n" for t in failed+replay)
        candidates = {"base":base}
        for label in manifest["conditions"][1:]:
            path = out/(label+".slie")
            flags = ["--protect-last",str(len(replay))] if label=="protected" else []
            recipe = subprocess.check_output([build/"slie-fit",model,path,"--epochs",str(EPOCHS),
                       "--seed","42",*flags],text=True,input=lines,timeout=600)
            meta = dict(line.split("\t") for line in recipe.splitlines())
            save(out/(label+"-fit.json"),meta)
            version = engine._stage(path,meta["adapter_id"],BASE)
            candidates[label] = generate(engine,version,tasks)
            save(out/(label+"-generation.json"),candidates[label])
            if not engine._retire(version):
                raise RuntimeError("could not retire adapter")
            print(label,"generation complete",round(time.monotonic()-start,2),flush=True)
    for label,rows in candidates.items():
        flags = [] if label=="base" else ["--adapter",out/(label+".slie")]
        for t in tasks:
            first = ids[t.name][0]
            raw = subprocess.check_output([cli,"score",model,"--q8","--from",str(first),*flags],
                      text=True,input=t.prompt+t.answer,timeout=90)
            stats = dict(row.split("\t") for row in raw.splitlines())
            if int(stats["targets"])!=len(ids[t.name])-first-1:
                raise ValueError("scored wrong number of targets")
            rows[t.name]["nll"] = float(stats["mean_nll"])
        save(out/(label+".json"),rows)
        if label!="base":
            result = compare(base,rows)
            save(out/(label+"-decision.json"),result)
            print(label,result["failures"],flush=True)
    print("seconds",time.monotonic()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    p.add_argument("--newline",action="store_true")
    args = p.parse_args()
    Path("runs").mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="alignment-",dir="runs"))
    print(directory,flush=True)
    run(args.model,args.build,directory,args.newline)
