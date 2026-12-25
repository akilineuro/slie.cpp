"""Joint first-value and closing-bracket repair on verified Python range outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_copy as prior, range_copy_eval as audit

r,read = prior.r,prior.read
BACKENDS = prior.prior.BACKENDS
HISTORY = (*prior.history,prior.fresh())


def panels():
    return dict(starts=[(i,8,True) for i in range(96,112)],
                lengths=[(i,n,True) for n in (3,13) for i in range(8)],
                both=[(i,3 if i%2==0 else 13,True) for i in range(112,128)])


def witness(case,row):
    i,n,hit = case
    if not hit or row["finish"]!="stop":
        return None
    if row["text"]==str(list(range(i,i+n+1))):
        return "end"
    if row["text"]==str(list(range(i+1,i+n))):
        # Compare the first different decimal token, including carries.
        for k,(x,y) in enumerate(zip(str(i),str(i+1))):
            if x!=y and x!="9":
                return k
            if x!=y:
                break
    return None


def design(a):
    a.output = a.previous
    spec = prior.design(a)
    audit.check(a,spec)
    required,errors = {},[]
    for backend in BACKENDS:
        report = audit.score(a,spec,backend)
        if report["lost"] or report["fresh_lost"]:
            raise ValueError("incomplete historical retention")
        keep,wrong = set(),{}
        for label,cases in zip(("history0","history1","history2","child"),HISTORY,strict=True):
            rows = read(a.previous/f"{backend}-{label}.json")
            keep |= audit.results(rows,cases)
            for case,row in zip(cases,rows,strict=True):
                pos = witness(case,row)
                if pos is not None:
                    wrong[case] = pos
        required[backend] = sorted(keep)
        errors.append(wrong)
    train = sorted((case,pos) for case,pos in errors[0].items() if errors[1].get(case)==pos)
    protect = sorted(set.union(*(set(s) for s in required.values())))
    all_cases = sum(HISTORY,[])+sum(panels().values(),[])
    if len(set(all_cases))!=272 or set(protect)&{c for c,p in train}:
        raise ValueError("overlapping cases")
    return dict(train=train,protect=protect,required=required,fresh=panels(),max_fresh=80,
                rule="retain all historical successes per backend and all fresh successes of both controls; "
                     "repair all witnesses completely and gain complete answers in each of three fresh groups")


def encode(a,spec):
    tasks = [c for c,p in spec["train"]]+spec["protect"]
    extra = spec.get("intermediate",[])
    tasks.extend(c for c,k in extra)
    texts = [t for i,n,h in tasks for t in (r.prompt(i,n,h),str(list(range(i,i+n))))]
    data = "".join(t.encode().hex()+"\n" for t in texts).encode()
    raw = subprocess.check_output([a.build/"slie","tokenize-batch",a.model,"--special"],input=data)
    ids = [list(map(int,line.split())) for line in raw.splitlines()]
    train,guards = [],[]
    for j,(case,x,y) in enumerate(zip(tasks,ids[::2],ids[1::2],strict=True)):
        digits = [15+int(d) for d in str(case[0])]
        if y[:len(digits)+2]!=[58,*digits,11] or y[-1]!=60:
            raise ValueError("unexpected list encoding")
        def record(k):
            return [len(x)+k,*x,*y[:k+1]]
        if j<len(spec["train"]):
            pos = spec["train"][j][1]
            k = len(y)-1 if pos=="end" else 1+pos
            if y[k] not in (*range(15,24),60):
                raise ValueError("unowned target")
            train.append(record(k))
        elif j>=len(tasks)-len(extra):
            from experiments.range_decisions import TEXT
            _,k = extra[j-len(tasks)]
            if ("".join(TEXT[t] for t in y)!=str(list(range(case[0],case[0]+case[1])))
                    or not 0<k<len(y)-1 or y[k] not in (11,23)):
                raise ValueError("invalid intermediate replay")
            guards.append(record(k))
        else:
            guards.extend((record(len(digits)),record(len(y)-1)))
    return "".join(" ".join(map(str,row))+"\n" for row in train+guards).encode(),len(guards)


def fit(a,spec):
    a.dest.mkdir(parents=True)
    (a.dest/"protocol.json").write_text(json.dumps(spec))
    data,count = encode(a,spec)
    (a.dest/"input.txt").write_bytes(data)
    print("witnesses",len(spec["train"]),"end",sum(p=="end" for c,p in spec["train"]),
          "protected",len(spec["protect"]),"records",count,flush=True)
    opts = ["--rectified-replay"] if spec.get("rectified") else []
    raw = subprocess.check_output([a.build/"slie-fit",a.model,a.dest/"joint.slie","--refit-tokens",
          *opts,"--parent",a.previous/"copy.slie","--dual-precision","--protect-last",str(count)],input=data)
    stats = dict(line.split("\t") for line in raw.decode().splitlines())
    (a.dest/"fit.json").write_text(json.dumps(stats))
    print(stats,flush=True)


def arguments(*,intermediate=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--root",type=Path,default=Path("runs/chat-mixed"))
    p.add_argument("--work",type=Path,default=Path("runs/range-retention/full"))
    p.add_argument("--previous",type=Path,default=Path("runs/range-start/copy"))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    p.add_argument("--action",choices=("fit","metal","cpu","audit"),default="fit")
    if intermediate:
        p.add_argument("--rectified",action="store_true")
        p.add_argument("--joint",type=Path,default=Path("runs/joint-range/full"))
    a = p.parse_args()
    a.source,a.out,a.dest = a.root/"first.jsonl",a.root/"repair",a.root/"sequence"
    return a


if __name__=="__main__":
    a = arguments()
    spec = design(a)
    a.dest = a.destination
    if a.action=="fit":
        fit(a,spec)
    else:
        from experiments.range_joint_eval import run
        run(a,spec)
