"""Post-trial CPU check for a uniform XOR projection scale on plain return lines."""
import argparse
import csv
import io
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import ending_validation as trial

exp,read = trial.exp,trial.read


def bound(target,competitor,lift):
    if not all(math.isfinite(x) for x in (target,competitor,lift)) or lift<0:
        raise ValueError("invalid projection evidence")
    if lift==0:
        return None
    return (competitor-target)/lift


def analyze(source,out,model,build):
    if read(out,"protocol")!=trial.protocol(out):
        raise ValueError("different validation tasks")
    blob = trial.fit.reproduce(source,out,model,build)
    tasks = trial.GROUPS["unlimited"]+trial.GROUPS["unlimited_controls"]
    token, = exp.encode(build,model," ^")
    width,vocab,rank = struct.unpack_from("<III",blob,8)
    projection = struct.unpack_from(f"<{rank}f",blob,120+4*rank*(width+token))
    if token>=vocab or projection.count(1.)!=1 or projection.count(0.)!=rank-1:
        raise ValueError("ambiguous XOR output")
    index = projection.index(1.)
    gate_token,minimum = struct.unpack_from("<If",blob,len(blob)-40)
    if token==gate_token:
        raise ValueError("XOR unexpectedly gated")
    records = []
    for task in tasks:
        prefix = exp.encode(build,model,task.prompt+" "+task.left)
        prompt = exp.encode(build,model,task.prompt)
        if prefix[:len(prompt)]!=prompt or prefix+[token]!=exp.encode(build,model,task.prompt+" "+task.left+" ^"):
            raise ValueError("unstable prefix")
        records.append([len(prefix),*prefix,token])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"ending.slie"
        path.write_bytes(blob)
        raw = subprocess.check_output([build/"slie","explain-sequences",model,"--activations",path],
            input=exp.lines(records),text=True,timeout=180)
    table = list(csv.DictReader(io.StringIO(raw),delimiter="\t"))
    if len(table)!=len(tasks)*2:
        raise ValueError("missing scores")
    traces = read(out,"cpu-traces")["ending"]
    answers = read(out,"cpu")["ending"]
    passed = trial.old.correct(answers,trial.FRESH,traces)
    report = {}
    for i,task in enumerate(tasks):
        name = task.name
        row = table[i*2+1]
        trial.gate.validate(row,6)
        if (row["adapter"]!=blob[-32:].hex() or int(row["target"])!=token or
                int(row["row"])!=i or int(row["position"])!=records[i][0]):
            raise ValueError("score identity mismatch")
        prompt = exp.encode(build,model,task.prompt)
        start = records[i][1+len(prompt):-1]
        trace = traces[name]
        reached = [e[0] for e in trace[:len(start)]]==start
        if reached and (len(trace)<=len(start) or trace[len(start)][0]!=int(row["predicted"])):
            raise ValueError("replay mismatch")
        raw_values = list(map(float,row["raw_projection"].split(",")))
        active = list(map(float,row["activation"].split(",")))
        if (len(raw_values)!=rank or len(active)!=rank or
                not all(map(math.isfinite,raw_values+active)) or
                active[index]!=max(0.,raw_values[index])):
            raise ValueError("unexpected XOR activation")
        lift = active[index]
        threshold = None
        if int(row["predicted"])!=token:
            threshold = bound(float(row["target_before"]),float(row["predicted_after"]),lift)
        report[name] = dict(component=index,raw=raw_values[index],reached=reached,correct=name in passed,target=task.target,
                            winner=bytes.fromhex(row["piece_hex"]).decode(),lift=lift,
                            tie_scale=threshold,row=row)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    args=parser.parse_args()
    result=analyze(**vars(args))
    exp.save(args.out/"plain.json",result)
    for name,entry in result.items():
        print(name,entry["reached"],entry["correct"],entry["winner"],entry["raw"],entry["lift"],entry["tie_scale"])
