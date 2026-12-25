"""Refit the lost range endpoints with dual-precision replay. Local trials only."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_range_sequence import results, verify
from experiments import range_sequence as seq
from experiments import range_repair as r

BACKENDS = ("metal","cpu")


def read(path):
    return json.loads(path.read_text())


def fresh():
    return [(i,8,True) for i in range(48,64)] + [(i,n,True) for n in (5,11) for i in range(16)]


def design(a):
    verify(a)
    history = {}
    lost = set()
    for backend in BACKENDS:
        def load(folder,name,tests):
            rows = read(folder/f"{backend}-{name}.json")
            return results(rows,tests),dict(zip(tests,rows,strict=True))
        parent,answers = load(a.dest,"history",r.cases())
        prior = set()
        for arm in ("base","candidate"):
            prior |= load(a.out,arm,r.cases())[0]
            prior |= load(a.dest,arm,seq.fresh())[0]
        second,more = load(a.dest,"candidate",seq.fresh())
        parent |= second
        answers.update(more)
        for case in prior-parent:
            i,n,h = case
            if answers[case]["text"]!=str(list(range(i,i+n+1))) or answers[case]["finish"]!="stop":
                raise ValueError("unexpected first error")
        lost |= prior-parent
        history[backend] = prior|parent
    keep = set.union(*history.values())-lost
    if not lost or not keep or set(fresh()) & set(r.cases()+seq.fresh()):
        raise ValueError("missing witnesses, replay or independent panel")
    return dict(repairs=sorted(lost),protect=sorted(keep),fresh=fresh(),
                required={b:sorted(rows) for b,rows in history.items()},
                rule="keep all historical successes per backend and all fresh base and parent successes, "
                     "gain over their union on unseen starts and lengths")


def encode(a,spec):
    cases = spec["repairs"]+spec["protect"]
    texts = [t for i,n,h in cases for t in (r.prompt(i,n,h),str(list(range(i,i+n))))]
    data = "".join(t.encode().hex()+"\n" for t in texts).encode()
    encoded = subprocess.check_output([a.build/"slie","tokenize-batch",a.model,"--special"],input=data)
    ids = [list(map(int,line.split())) for line in encoded.splitlines()]
    if len(ids)!=len(texts):
        raise ValueError("tokenization failed")
    rows = []
    for j,(x,y) in enumerate(zip(ids[::2],ids[1::2],strict=True)):
        if y[-1]!=60 or 11 not in y[-5:]:
            raise ValueError("expected comma and final bracket")
        # The last five positions include the final comma, space, digits and bracket.
        count = 1 if j<len(spec["repairs"]) else 5
        rows.append([len(x)+len(y)-count,*x,*y])
    return "".join(" ".join(map(str,row))+"\n" for row in rows).encode()


def fit(a,spec):
    a.work.mkdir(parents=True)
    (a.work/"design.json").write_text(json.dumps(spec))
    data = encode(a,spec)
    (a.work/"input.txt").write_bytes(data)
    path = a.work/"child.slie"
    cmd = [a.build/"slie-fit",a.model,path,"--refit-token","--dual-precision","--parent",
           a.dest/"candidate.slie","--protect-last",str(len(spec["protect"]))]
    check = subprocess.run(cmd,input=data,capture_output=True)
    if not check.returncode or b"128 MiB" not in check.stderr or path.exists():
        raise ValueError("expected retained-logit memory refusal")
    (a.work/"retained.log").write_bytes(check.stderr)
    output = subprocess.check_output([*cmd,"--recompute-logits"],input=data)
    stats = dict(line.split("\t") for line in output.decode().splitlines())
    (a.work/"fit.json").write_text(json.dumps(stats))
    print(stats,flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    p.add_argument("--action",choices=("fit","cpu","metal","audit"),default="fit")
    a = p.parse_args()
    a.source,a.out,a.dest = a.root/"first.jsonl",a.root/"repair",a.root/"sequence"
    return a


if __name__=="__main__":
    args = arguments()
    spec = design(args)
    if args.action=="fit":
        fit(args,spec)
    else:
        from experiments.range_retention_eval import run
        run(args,spec)
