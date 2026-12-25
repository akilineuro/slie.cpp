"""Locate changed CPU greedy decisions under the shared generated prefix."""
import argparse
import csv
import io
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import selective_gate as gate
from experiments.mask_constants import probe_failure


def divergent_position(base,candidate):
    for i,(a,b) in enumerate(zip(base,candidate)):
        if a[0]!=b[0]:
            return i
    raise ValueError("no divergent tokens")


def explain(feedback,out,model,build):
    rows = gate.read(out,"cpu")
    traces = gate.read(out,"cpu-traces")
    good = {k:gate.old.correct(rows[k],gate.FRESH,traces[k]) for k in gate.ARMS}
    changes = good["base"]^good["gated"]
    tasks = [t for t in gate.FRESH if t.name in changes]
    report,records = {},[]
    for t in tasks:
        n = t.name
        base = traces["base"][n]
        at = divergent_position(base,traces["gated"][n])
        prefix = gate.exp.encode(build,model,t.prompt)+[r[0] for r in base[:at]]
        records.append([len(prefix),*prefix,base[at][0]])
        label = "lost" if n in good["base"] else "won"
        failed = "gated" if label=="lost" else "base"
        report[n] = dict(status=label,generated_index=at,witness=probe_failure(t,rows[failed][n]))
    if not tasks:
        return report
    versions = gate.heads(feedback,out,model)
    raw = subprocess.check_output([build/"slie","explain-sequences",model,*[v[0] for v in versions.values()]],
            input=gate.exp.lines(records),text=True,timeout=300)
    table = list(csv.DictReader(io.StringIO(raw),delimiter="\t"))
    if len(table)!=len(tasks)*len(gate.ARMS):
        raise ValueError("missing rows")
    for i,t in enumerate(tasks):
        result = report[t.name]
        at = result["generated_index"]
        group = table[3*i:3*i+3]
        for arm,row in zip(gate.ARMS,group,strict=True):
            identity = "base" if arm=="base" else versions[arm][1]
            if (int(row["row"])!=i or int(row["position"])!=records[i][0] or
                    int(row["target"])!=records[i][-1] or row["adapter"]!=identity):
                raise ValueError("invalid identity")
            if arm in ("base","gated") and int(row["predicted"])!=traces[arm][t.name][at][0]:
                raise ValueError("mismatched greedy decision")
            gate.validate(row,0 if arm=="base" else int(gate.read(feedback,"guarded-fit")["sequence_rank"]))
        result["scores"] = group
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feedback",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    args = parser.parse_args()
    report = explain(**vars(args))
    gate.exp.save(args.out/"divergence.json",report)
    for n,r in report.items():
        print(n,r["status"],r["generated_index"],*[bytes.fromhex(v["piece_hex"]) for v in r["scores"]])
